"""Offline inference test to debug smolvla model output format and values.

Usage:
    python training/debug_inference.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import h5py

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
        arr = arr[0, 0]  # (B, chunk_size, action_dim) -> (action_dim,)
    elif arr.ndim == 2:
        arr = arr[0]      # (B, action_dim) -> (action_dim,)
    return arr.astype(np.float32)


def main():
    policy_dir = Path("training/checkpoints/smolvla_ft_wrap/checkpoints/030000/pretrained_model")
    dataset_root = Path("training/lerobot_dataset/realman_collected_wrap_clean")
    dataset_repo_id = "local/realman_collected_wrap_clean"

    print("=" * 60)
    print(f"Policy path: {policy_dir}")
    print(f"Dataset root: {dataset_root}")

    # Load config
    cfg = PreTrainedConfig.from_pretrained(policy_dir)
    cfg.pretrained_path = policy_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.device = device
    cfg.use_amp = False

    print(f"Device: {device}")
    print(f"n_obs_steps: {cfg.n_obs_steps}")
    print(f"chunk_size: {cfg.chunk_size}")
    print(f"n_action_steps: {cfg.n_action_steps}")

    # Load dataset metadata
    ds_meta = LeRobotDatasetMetadata(dataset_repo_id, root=str(dataset_root))

    # Use factory API to create policy and processors
    policy = make_policy(cfg, ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(policy_dir),
        dataset_stats=ds_meta.stats,
    )

    print(f"\nPolicy class: {type(policy).__name__}")

    # Get a sample from dataset
    print("\n" + "=" * 60)
    print("Loading a sample from the dataset...")

    ep_dataset = LeRobotDataset(
        repo_id=dataset_repo_id,
        root=str(dataset_root),
        episodes=[0],
    )

    # Get first frame
    sample = ep_dataset[0]
    print(f"Sample keys: {list(sample.keys())}")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}, range=[{v.min():.3f}, {v.max():.3f}]")
        elif isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}, range=[{v.min():.3f}, {v.max():.3f}]")
        else:
            print(f"  {k}: type={type(v).__name__}, value={v}")

    # Check action from dataset
    if "action" in sample:
        action_gt = sample["action"].numpy() if isinstance(sample["action"], torch.Tensor) else sample["action"]
        print(f"\nGround truth action: {action_gt}")
        print(f"  action[:7] (joints rad): {np.round(np.rad2deg(action_gt[:7]), 1)} deg")
        print(f"  action[7] (gripper): {action_gt[7]:.3f}")

    # Manually build an observation dict similar to run_demo.py
    print("\n" + "=" * 60)
    print("Running model inference...")

    obs_state = sample["observation.state"].unsqueeze(0) if isinstance(sample["observation.state"], torch.Tensor) else torch.from_numpy(sample["observation.state"]).unsqueeze(0)
    obs_img = sample["observation.images.head"].unsqueeze(0) if isinstance(sample["observation.images.head"], torch.Tensor) else torch.from_numpy(sample["observation.images.head"]).unsqueeze(0)

    obs = {
        "observation.state": obs_state,
        "observation.images.head": obs_img,
        "task": ["pick up turtle toy and place into paper box, then return home"],
    }

    print(f"  observation.state shape: {obs['observation.state'].shape}")
    print(f"  observation.images.head shape: {obs['observation.images.head'].shape}")
    print(f"  observation.images.head dtype: {obs['observation.images.head'].dtype}")
    print(f"  observation.images.head range: [{obs['observation.images.head'].min():.4f}, {obs['observation.images.head'].max():.4f}]")

    with torch.no_grad():
        proc = preprocessor(obs)
        raw_action = policy.select_action(proc)
        action = postprocessor(raw_action)

    print(f"\nRaw action (before postprocessor) type: {type(raw_action)}")
    if isinstance(raw_action, torch.Tensor):
        print(f"  shape: {raw_action.shape}, dtype: {raw_action.dtype}")
        print(f"  values: {raw_action}")
    else:
        print(f"  value: {raw_action}")

    print(f"\nAction after postprocessor type: {type(action)}")
    if isinstance(action, torch.Tensor):
        print(f"  shape: {action.shape}, dtype: {action.dtype}")
    else:
        print(f"  value: {action}")

    # Unwrap action properly (take first step of chunk)
    action_arr = to_numpy_action(action)

    print(f"\n" + "=" * 60)
    print("Model output action (first step of chunk):")
    print(f"  shape: {action_arr.shape}")
    print(f"  values: {action_arr}")
    print(f"  joints deg: {np.round(np.rad2deg(action_arr[:7]), 1)}")

    print(f"\nGround truth action:")
    print(f"  joints deg: {np.round(np.rad2deg(action_gt[:7]), 1)}")

    # Compare output with action range stats
    print("\n" + "=" * 60)
    print("Comparing output with dataset action stats...")
    import safetensors
    stats_path = policy_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if stats_path.exists():
        tensors = safetensors.safe_open(str(stats_path), "pt")
        act_min = tensors.get_tensor("action.min").numpy()
        act_max = tensors.get_tensor("action.max").numpy()
        act_mean = tensors.get_tensor("action.mean").numpy()
        act_std = tensors.get_tensor("action.std").numpy()

        print(f"  action.min: {act_min}")
        print(f"  action.max: {act_max}")
        print(f"  action.mean: {act_mean}")
        print(f"  action.std: {act_std}")

        for i in range(min(8, len(action_arr))):
            in_range = act_min[i] <= action_arr[i] <= act_max[i]
            print(f"  Joint {i}: {action_arr[i]:+.4f} rad ({np.rad2deg(action_arr[i]):+.1f} deg)  range=[{act_min[i]:+.2f}, {act_max[i]:+.2f}]  {'OK' if in_range else 'OUT OF RANGE!'}")
    else:
        print(f"  Stats file not found at: {stats_path}")

    # Additional debug: check the observation.state from dataset (is it angle format?)
    print("\n" + "=" * 60)
    print("Dataset observation.state inspection:")
    obs_state_np = sample["observation.state"].numpy() if isinstance(sample["observation.state"], torch.Tensor) else sample["observation.state"]
    print(f"  observation.state shape: {obs_state_np.shape}")
    print(f"  observation.state[:8] (qpos): {obs_state_np[:8]}")
    print(f"  observation.state[:7] in deg: {np.round(np.rad2deg(obs_state_np[:7]), 1)}")
    print(f"  observation.state[7] (gripper): {obs_state_np[7]:.3f}")
    if len(obs_state_np) >= 16:
        print(f"  observation.state[8:16] (qvel): {obs_state_np[8:16]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
