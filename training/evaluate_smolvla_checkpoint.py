"""Offline sanity check for a SmolVLA checkpoint on the local LeRobot dataset.

This does not connect to the robot.  It samples frames from the exported
dataset, runs the policy, and compares the first predicted action with the
ground-truth action stored in the dataset.

Example:
    python training/evaluate_smolvla_checkpoint.py \
        --policy-path training/checkpoints/smolvla_ft_wrap/checkpoints/030000/pretrained_model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies import make_policy, make_pre_post_processors


def to_numpy_action(action_out) -> np.ndarray:
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]
    elif arr.ndim == 2:
        arr = arr[0]
    return arr.astype(np.float32)


def as_batched_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    return tensor.float().unsqueeze(0)


def angular_abs_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--dataset-repo-id", default="local/realman_collected_wrap_clean")
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--episode", type=int, default=None, help="Evaluate a single episode index.")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Do not reset the action queue between sampled frames. Useful only when evaluating ordered consecutive frames.",
    )
    args = parser.parse_args()

    policy_dir = Path(args.policy_path)
    cfg = PreTrainedConfig.from_pretrained(policy_dir)
    cfg.pretrained_path = policy_dir
    cfg.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg.use_amp = False

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    policy = make_policy(cfg=cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_dir),
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
        dataset_stats=ds_meta.stats,
    )
    policy.eval()
    policy.reset()

    episodes = [args.episode] if args.episode is not None else None
    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, episodes=episodes)
    n = len(dataset)
    if n == 0:
        raise RuntimeError("Dataset is empty.")

    if args.samples >= n:
        indices = list(range(n))
    else:
        indices = np.linspace(0, n - 1, args.samples, dtype=int).tolist()

    joint_abs_errors = []
    grip_abs_errors = []
    raw_dmax_values = []

    print(f"[Eval] policy={policy_dir}")
    print(f"[Eval] dataset={args.dataset_root}, frames={n}, samples={len(indices)}, device={cfg.device}")

    with torch.no_grad():
        for sample_idx, dataset_idx in enumerate(indices):
            if not args.continuous:
                policy.reset()

            sample = dataset[dataset_idx]
            obs = {
                "observation.state": as_batched_tensor(sample["observation.state"]),
                "observation.images.head": as_batched_tensor(sample["observation.images.head"]),
                "task": [args.task],
            }
            gt = sample["action"]
            gt = gt.detach().cpu().numpy() if isinstance(gt, torch.Tensor) else np.asarray(gt, dtype=np.float32)

            proc = preprocessor(obs)
            if args.continuous:
                raw = policy.select_action(proc)
            else:
                raw = policy.predict_action_chunk(proc)
            pred = to_numpy_action(postprocessor(raw))

            joint_err = angular_abs_error(pred[:7], gt[:7])
            grip_err = abs(float(pred[7] - gt[7]))
            state = obs["observation.state"][0].detach().cpu().numpy()
            raw_dmax = float(np.max(angular_abs_error(pred[:7], state[:7])))

            joint_abs_errors.append(joint_err)
            grip_abs_errors.append(grip_err)
            raw_dmax_values.append(raw_dmax)

            print(
                f"[Eval] sample={sample_idx:02d} dataset_idx={dataset_idx} "
                f"joint_mae_deg={np.rad2deg(np.mean(joint_err)):.1f} "
                f"joint_max_deg={np.rad2deg(np.max(joint_err)):.1f} "
                f"grip_err={grip_err:.3f} raw_dmax={raw_dmax:.3f}"
            )
            print(f"       gt_deg={np.round(np.rad2deg(gt[:7]), 1).tolist()} grip={gt[7]:.3f}")
            print(f"     pred_deg={np.round(np.rad2deg(pred[:7]), 1).tolist()} grip={pred[7]:.3f}")

    joint_abs_errors = np.asarray(joint_abs_errors)
    print("[Eval] Summary:")
    print(f"  joint_mae_deg={np.rad2deg(np.mean(joint_abs_errors)):.2f}")
    print(f"  joint_p90_deg={np.rad2deg(np.quantile(joint_abs_errors, 0.90)):.2f}")
    print(f"  grip_mae={float(np.mean(grip_abs_errors)):.4f}")
    print(f"  raw_dmax_mean={float(np.mean(raw_dmax_values)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
