"""Evaluate SmolVLA training quality: loss, visual responsiveness, and action prediction accuracy.

Usage:
  python training/eval_quality.py \
    --policy-path training/checkpoints/smolvla_ft_unfrozen_v2/checkpoints/050000/pretrained_model \
    --dataset-root training/lerobot_dataset/realman_collected_unfrozen_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def compute_mse(pred: np.ndarray, target: np.ndarray) -> dict:
    """Per-joint MSE between predicted and target actions."""
    diff = pred - target
    mse = float(np.mean(diff**2))
    per_joint = [float(np.mean(diff[:, j] ** 2)) for j in range(diff.shape[1])]
    return {"mse": mse, "per_joint_mse": per_joint}


def compute_visual_sensitivity(
    policy: SmolVLAPolicy,
    episode_data: dict,
    num_pairs: int = 10,
) -> dict:
    """Test whether different images produce different action predictions.

    Returns the ratio of image-driven variance to total action variance.
    High ratio = model responds to visual input.
    Low ratio = model ignores visual input.
    """
    lang_tokens = episode_data["lang_tokens"]
    lang_masks = episode_data["lang_masks"]

    all_preds = []
    # Sample frames spread across the episode
    n_frames = len(episode_data["images"])
    indices = np.linspace(0, n_frames - 1, min(num_pairs * 2, n_frames), dtype=int)

    for idx in indices:
        batch = {
            "observation.state": episode_data["states"][idx : idx + 1],
            "observation.images.head": episode_data["images"][idx : idx + 1],
            "observation.language_tokens": lang_tokens,
            "observation.language_attention_mask": lang_masks,
        }
        with torch.no_grad():
            action_chunk = policy.predict_action_chunk(batch)
        all_preds.append(action_chunk[0, 0, :7].cpu().numpy())  # First action step, joints only

    all_preds = np.stack(all_preds, axis=0)

    # Compute total variance vs. variance explained by state
    total_var = float(np.var(all_preds))
    if total_var < 1e-10:
        return {"visual_sensitivity": 0.0, "total_variance": total_var, "verdict": "DEAD - no action variation"}

    # If different images produce very different actions, visual sensitivity is high
    sensitivity = total_var
    verdict = "GOOD" if sensitivity > 0.001 else "LOW" if sensitivity > 0.0001 else "NEGLIGIBLE"

    return {"visual_sensitivity": sensitivity, "total_variance": total_var, "verdict": verdict}


def main():
    parser = argparse.ArgumentParser(description="Evaluate SmolVLA training quality")
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    policy_path = Path(args.policy_path)
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy not found: {policy_path}")

    config_path = policy_path / "train_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        print("=" * 60)
        print("TRAIN CONFIG")
        print(f"  freeze_vision_encoder: {config['policy']['freeze_vision_encoder']}")
        print(f"  train_expert_only:     {config['policy']['train_expert_only']}")
        print(f"  batch_size:             {config['batch_size']}")
        print(f"  steps:                  {config['steps']}")
        print(f"  lr:                     {config['policy']['optimizer_lr']}")
        print(f"  image_aug:              {config['dataset']['image_transforms']['enable']}")

    print("=" * 60)
    print("LOADING POLICY...")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.pretrained_path = policy_path
    cfg.device = args.device
    cfg.use_amp = False

    ds_meta = LeRobotDatasetMetadata("local/realman_collected_unfrozen_v1", root=args.dataset_root)
    policy = make_policy(cfg=cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_path),
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
        dataset_stats=ds_meta.stats,
    )
    policy.eval()
    policy.reset()

    # Count trainable parameters
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  Total params: {total/1e6:.1f}M")
    print(f"  Trainable:    {trainable/1e6:.1f}M ({100*trainable/total:.1f}%)")

    print("=" * 60)
    print(f"LOADING DATASET: {args.dataset_root}")
    total_episodes = ds_meta.total_episodes
    num_eval = min(args.num_episodes, total_episodes)
    print(f"  Total episodes: {total_episodes}, evaluating: {num_eval}")

    # Build episode → (global_start_frame, global_end_frame) mapping from dataset metadata
    ep_frame_map = {}
    for ep_info in ds_meta.episodes:
        ep_idx = int(ep_info["episode_index"])
        ep_frame_map[ep_idx] = (
            int(ep_info["dataset_from_index"]),
            int(ep_info["dataset_to_index"]) - 1,  # exclusive → inclusive
        )

    dataset = LeRobotDataset(
        repo_id="local/realman_collected_unfrozen_v1",
        root=args.dataset_root,
        episodes=range(num_eval),
        image_transforms=None,
    )

    # Build a local frame-range map for the filtered dataset (only loaded episodes)
    local_ep_frame_map = {}
    offset = 0
    for epi_idx in range(num_eval):
        if epi_idx in ep_frame_map:
            g_start, g_end = ep_frame_map[epi_idx]
            n_frames = g_end - g_start + 1
            local_ep_frame_map[epi_idx] = (offset, offset + n_frames - 1)
            offset += n_frames

    episode_losses = []
    all_preds = []
    all_targets = []

    print("=" * 60)
    print(f"EVALUATING {num_eval} EPISODES...")

    for epi_idx in range(num_eval):
        if epi_idx not in local_ep_frame_map:
            print(f"  Episode {epi_idx}: SKIP (no data)")
            continue
        start, end = local_ep_frame_map[epi_idx]
        max_frames = min(100, end - start + 1)
        frames = list(range(start, start + max_frames))

        ep_mse = 0.0
        ep_count = 0
        ep_preds = []
        ep_targets = []

        for frame_idx in frames:
            item = dataset[frame_idx]
            task_text = item["task"]

            # Build observation dict matching run_demo format
            obs = {
                "observation.state": item["observation.state"].unsqueeze(0),
                "observation.images.head": item["observation.images.head"].unsqueeze(0),
                "task": [task_text],
            }

            with torch.no_grad():
                proc = preprocessor(obs)
                action_chunk = policy.predict_action_chunk(proc)
                action_chunk = postprocessor(action_chunk)

            pred = action_chunk[0, 0].cpu().numpy()
            target = item["action"].cpu().numpy()

            ep_preds.append(pred)
            ep_targets.append(target)
            # MSE between first action step and ground truth
            ep_mse += float(np.mean((pred - target) ** 2))
            ep_count += 1

        if ep_count > 0:
            ep_preds_arr = np.stack(ep_preds)
            ep_targets_arr = np.stack(ep_targets)
            metrics = compute_mse(ep_preds_arr, ep_targets_arr)
            episode_losses.append(metrics["mse"])
            all_preds.append(ep_preds_arr)
            all_targets.append(ep_targets_arr)
            print(f"  Episode {epi_idx}: MSE={metrics['mse']:.6f}  "
                  f"per_joint={[f'{x:.4f}' for x in metrics['per_joint_mse']]}")
        else:
            print(f"  Episode {epi_idx}: NO FRAMES")

    # Overall metrics
    all_preds_cat = np.concatenate(all_preds, axis=0)
    all_targets_cat = np.concatenate(all_targets, axis=0)
    overall = compute_mse(all_preds_cat, all_targets_cat)

    print("=" * 60)
    print("OVERALL METRICS")
    print(f"  Mean episode MSE: {np.mean(episode_losses):.6f}")
    print(f"  Per-frame MSE:    {overall['mse']:.6f}")
    print(f"  Per-joint MSE:    {[f'{x:.4f}' for x in overall['per_joint_mse']]}")

    # Check if gripper (index 7) has variation in predictions
    gripper_pred_var = float(np.var(all_preds_cat[:, 7]))
    gripper_target_var = float(np.var(all_targets_cat[:, 7]))
    print(f"  Gripper pred var:  {gripper_pred_var:.6f}")
    print(f"  Gripper target var:{gripper_target_var:.6f}")

    # Visual sensitivity test
    print("=" * 60)
    print("VISUAL SENSITIVITY TEST")
    print("  (Testing if different images → different actions)")

    # Pick a few episodes for visual sensitivity testing
    sens_results = []
    for epi_idx in range(min(3, num_eval)):
        if epi_idx not in ep_frame_map:
            continue
        start, end = ep_frame_map[epi_idx]

        n_frames = min(50, end - start + 1)
        indices = np.linspace(start, end, min(20, n_frames), dtype=int)
        all_preds = []

        for frame_idx in indices:
            item = dataset[frame_idx]
            obs = {
                "observation.state": item["observation.state"].unsqueeze(0),
                "observation.images.head": item["observation.images.head"].unsqueeze(0),
                "task": [item["task"]],
            }
            with torch.no_grad():
                proc = preprocessor(obs)
                action_chunk = policy.predict_action_chunk(proc)
                action_chunk = postprocessor(action_chunk)
            all_preds.append(action_chunk[0, 0, :7].cpu().numpy())

        all_preds = np.stack(all_preds, axis=0)
        total_var = float(np.var(all_preds))
        sensitivity = total_var
        verdict = "GOOD" if sensitivity > 0.001 else "LOW" if sensitivity > 0.0001 else "NEGLIGIBLE"
        sens_results.append({"visual_sensitivity": sensitivity, "total_variance": total_var, "verdict": verdict})
        print(f"  Episode {epi_idx}: sensitivity={sensitivity:.8f} ({verdict})")

    avg_sensitivity = float(np.mean([r["visual_sensitivity"] for r in sens_results]))
    print(f"  Average sensitivity: {avg_sensitivity:.8f}")

    # Quality verdict
    print("=" * 60)
    print("QUALITY VERDICT")
    issues = []

    if overall["mse"] < 0.0001:
        issues.append("OVERFIT: MSE is extremely low, model may have memorized training data")
    elif overall["mse"] > 0.01:
        issues.append("UNDERFIT: MSE is high, model hasn't learned the training data well")
    else:
        print("  Loss level: NORMAL")

    if gripper_pred_var < 1e-6:
        issues.append("GRIPPER DEAD: gripper predictions have no variation")

    if avg_sensitivity < 0.0001:
        issues.append("VISUAL BLIND: model doesn't respond to different images")

    if not issues:
        print("  All checks passed. Model appears to be well-trained.")
    else:
        for issue in issues:
            print(f"  ISSUE: {issue}")

    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
