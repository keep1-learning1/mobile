"""Offline rollout: run the policy on recorded dataset episodes and compare with ground truth.

Usage:
    python training/offline_rollout.py                           # default
    python training/offline_rollout.py --num-episodes 3          # test 3 episodes
    python training/offline_rollout.py --max-steps 50            # limit steps per episode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors


def to_numpy_action(action_out) -> np.ndarray:
    """Take first step of action chunk."""
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]  # (B, chunk_size, action_dim)
    elif arr.ndim == 2:
        arr = arr[0]      # (B, action_dim)
    return arr.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Offline rollout evaluation")
    parser.add_argument(
        "--policy-path",
        default="training/checkpoints/smolvla_ft_wrap/checkpoints/030000/pretrained_model",
    )
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--dataset-repo-id", default="local/realman_collected_wrap_clean")
    parser.add_argument(
        "--task",
        default="pick up turtle toy and place into paper box, then return home",
    )
    parser.add_argument("--num-episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    policy_dir = Path(args.policy_path)
    if not policy_dir.exists():
        raise FileNotFoundError(f"Policy not found: {policy_dir}")

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    # Load policy
    print(f"[1/3] Loading policy from {policy_dir} ...")
    cfg = PreTrainedConfig.from_pretrained(policy_dir)
    cfg.pretrained_path = policy_dir
    cfg.device = device
    cfg.use_amp = False

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    policy = make_policy(cfg=cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_dir),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
        dataset_stats=ds_meta.stats,
    )
    policy.eval()
    print(f"  n_obs_steps={cfg.n_obs_steps}, chunk_size={cfg.chunk_size}")
    print(f"  Policy class: {type(policy).__name__}")

    # Get available episodes
    print(f"\n[2/3] Loading dataset episodes ...")
    full_dataset = LeRobotDataset(
        repo_id=args.dataset_repo_id,
        root=args.dataset_root,
    )
    num_available = full_dataset.meta.total_episodes
    print(f"  Total episodes: {num_available}")
    ep_indices = list(range(min(args.num_episodes, num_available)))
    print(f"  Testing episodes: {ep_indices}")

    # Evaluate
    print(f"\n[3/3] Running offline rollouts ...")
    all_joint_errors_deg = []
    all_gripper_errors = []

    for ep_idx in ep_indices:
        ep_dataset = LeRobotDataset(
            repo_id=args.dataset_repo_id,
            root=args.dataset_root,
            episodes=[ep_idx],
        )
        episode_length = len(ep_dataset)
        num_steps = min(episode_length, args.max_steps)

        print(f"\n{'=' * 60}")
        print(f"Episode {ep_idx}: {episode_length} frames, testing {num_steps} steps")

        policy.reset()
        joint_errors_deg = []
        gripper_errors = []

        for step in range(num_steps):
            sample = ep_dataset[step]

            obs_state = sample["observation.state"]
            obs_img = sample["observation.images.head"]
            action_gt = sample["action"]

            # Build observation dict matching run_demo.py format
            obs = {
                "observation.state": obs_state.unsqueeze(0) if isinstance(obs_state, torch.Tensor) else torch.from_numpy(obs_state).unsqueeze(0),
                "observation.images.head": obs_img.unsqueeze(0) if isinstance(obs_img, torch.Tensor) else torch.from_numpy(obs_img).unsqueeze(0),
                "task": [args.task],
            }

            with torch.no_grad():
                proc = preprocessor(obs)
                raw_action = policy.select_action(proc)
                action_post = postprocessor(raw_action)

            action_pred = to_numpy_action(action_post)

            gt = action_gt.numpy() if isinstance(action_gt, torch.Tensor) else np.asarray(action_gt)
            gt = gt.astype(np.float32).squeeze()

            joint_err = np.abs(np.rad2deg(action_pred[:7]) - np.rad2deg(gt[:7]))
            grip_err = abs(action_pred[7] - gt[7])

            joint_errors_deg.append(joint_err)
            gripper_errors.append(grip_err)

            if step < 3 or step == num_steps - 1 or step % 50 == 0:
                print(f"  Step {step:3d}: pred={np.round(np.rad2deg(action_pred[:7]), 1)}  gt={np.round(np.rad2deg(gt[:7]), 1)}  err_mean={np.mean(joint_err):.1f}°  grip_err={grip_err:.3f}")

        joint_errors_deg = np.array(joint_errors_deg)
        gripper_errors = np.array(gripper_errors)

        print(f"  --- Episode {ep_idx} Summary ---")
        print(f"  Joint MAE: {np.mean(joint_errors_deg):.1f}°   (per-joint: {np.round(np.mean(joint_errors_deg, axis=0), 1)})")
        print(f"  Gripper MAE: {np.mean(gripper_errors):.3f}")
        print(f"  Joint RMSE: {np.sqrt(np.mean(joint_errors_deg ** 2)):.1f}°")

        all_joint_errors_deg.append(joint_errors_deg.mean())
        all_gripper_errors.append(gripper_errors.mean())

    print(f"\n{'=' * 60}")
    print("OVERALL SUMMARY")
    print(f"  Average Joint MAE: {np.mean(all_joint_errors_deg):.1f}°")
    print(f"  Average Gripper MAE: {np.mean(all_gripper_errors):.3f}")
    print(f"  Episodes tested: {len(ep_indices)}/{num_available}")

    overall_mae = np.mean(all_joint_errors_deg)
    if overall_mae < 5.0:
        print(f"\n  RESULT: PASS  (Joint MAE < 5°, model tracks demonstrations well)")
    elif overall_mae < 15.0:
        print(f"\n  RESULT: OK  (Joint MAE < 15°, model has some deviation but within range)")
    else:
        print(f"\n  RESULT: FAIL  (Joint MAE >= 15°, model deviates significantly from demonstrations)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
