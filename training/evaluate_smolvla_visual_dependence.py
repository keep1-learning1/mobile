"""Measure whether a SmolVLA checkpoint actually uses the camera image.

The important test is causal: keep the same robot state and task text, then
swap only the image. If actions barely change, the policy is effectively blind
to the object even if ordinary offline loss looks good.

Example:
  .venv_smolvla312/bin/python training/evaluate_smolvla_visual_dependence.py \
    --policy-path training/checkpoints/smolvla_ft5/checkpoints/030000/pretrained_model \
    --dataset-root training/lerobot_dataset/realman_collected_clean \
    --dataset-repo-id local/realman_collected_clean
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


def _batched(value: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.float().unsqueeze(0)
    return torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)


def _first_action(action_out) -> np.ndarray:
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().cpu().float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]
    elif arr.ndim == 2:
        arr = arr[0]
    return arr.astype(np.float32)


def _angular_l1(a: np.ndarray, b: np.ndarray) -> float:
    diff = (a[:7] - b[:7] + np.pi) % (2.0 * np.pi) - np.pi
    grip = np.asarray([a[7] - b[7]], dtype=np.float32)
    return float(np.mean(np.abs(np.concatenate([diff, grip]))))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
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

    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    n = len(dataset)
    if n < 2:
        raise RuntimeError("Dataset needs at least two frames.")

    base_indices = np.linspace(0, n - 1, min(args.samples, n), dtype=int)
    swap_indices = rng.integers(0, n, size=len(base_indices))

    normal_err = []
    shuffled_image_delta = []
    black_image_delta = []
    zero_state_delta = []
    fixed_state_image_delta = []
    fixed_image_state_delta = []

    fixed_item = dataset[int(base_indices[len(base_indices) // 2])]
    fixed_state = fixed_item["observation.state"]
    fixed_image = fixed_item["observation.images.head"]

    def predict(state, image, task: str) -> np.ndarray:
        obs = {
            "observation.state": _batched(state),
            "observation.images.head": _batched(image),
            "task": [task],
        }
        policy.reset()
        with torch.no_grad():
            proc = preprocessor(obs)
            action = policy.predict_action_chunk(proc)
            action = postprocessor(action)
        return _first_action(action)

    with torch.no_grad():
        for base_idx, swap_idx in zip(base_indices, swap_indices):
            item = dataset[int(base_idx)]
            swap_item = dataset[int(swap_idx)]
            task = item.get("task", args.task)

            state = item["observation.state"]
            image = item["observation.images.head"]
            target = item["action"]
            if isinstance(target, torch.Tensor):
                target = target.detach().cpu().numpy()
            else:
                target = np.asarray(target, dtype=np.float32)

            normal = predict(state, image, task)
            shuffled = predict(state, swap_item["observation.images.head"], task)
            black = predict(state, torch.zeros_like(image), task)
            zero_state = predict(torch.zeros_like(state), image, task)
            fixed_state_img = predict(fixed_state, image, task)
            fixed_state_swap_img = predict(fixed_state, swap_item["observation.images.head"], task)
            fixed_img_state = predict(state, fixed_image, task)
            fixed_img_fixed_state = predict(fixed_state, fixed_image, task)

            normal_err.append(_angular_l1(normal, target))
            shuffled_image_delta.append(_angular_l1(normal, shuffled))
            black_image_delta.append(_angular_l1(normal, black))
            zero_state_delta.append(_angular_l1(normal, zero_state))
            fixed_state_image_delta.append(_angular_l1(fixed_state_img, fixed_state_swap_img))
            fixed_image_state_delta.append(_angular_l1(fixed_img_state, fixed_img_fixed_state))

    def summary(name: str, values: list[float]) -> None:
        arr = np.asarray(values, dtype=np.float32)
        print(
            f"{name:24s} mean={arr.mean():.6f} "
            f"p50={np.quantile(arr, 0.50):.6f} p90={np.quantile(arr, 0.90):.6f}"
        )

    print(f"policy={policy_dir}")
    print(f"dataset={args.dataset_root} samples={len(base_indices)}")
    print("All values are action L1 in rad/gripper units; larger means more dependence.")
    summary("normal_error", normal_err)
    summary("shuffle_image_delta", shuffled_image_delta)
    summary("black_image_delta", black_image_delta)
    summary("zero_state_delta", zero_state_delta)
    summary("fixed_state_img_delta", fixed_state_image_delta)
    summary("fixed_image_state_delta", fixed_image_state_delta)

    img_dep = float(np.mean(fixed_state_image_delta))
    state_dep = float(np.mean(fixed_image_state_delta))
    ratio = img_dep / max(state_dep, 1e-8)
    print(f"image_vs_state_ratio={ratio:.4f}")
    if ratio < 0.1:
        print("verdict=VISUAL_BLIND_OR_STATE_DOMINATED")
    elif ratio < 0.5:
        print("verdict=WEAK_VISUAL_DEPENDENCE")
    else:
        print("verdict=VISUAL_DEPENDENCE_PRESENT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
