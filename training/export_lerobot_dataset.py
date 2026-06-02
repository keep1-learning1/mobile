"""Convert collected_data HDF5 episodes into local LeRobotDataset format.

Usage example:
  python -m training.export_lerobot_dataset \
    --data collected_data \
    --out training/lerobot_dataset/realman_collected \
    --repo-id local/realman_collected \
    --task "teleop realman imitation" \
    --fps 30
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

import h5py


def _names(prefix: str, dim: int) -> list[str]:
    return [f"{prefix}_{i:03d}" for i in range(dim)]


def _wrap_to_pi(values: np.ndarray) -> np.ndarray:
    return ((values + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def _unwrap_joints(values: np.ndarray, joint_indices: list[int]) -> np.ndarray:
    """Unwrap joint angles to remove 360° discontinuities before wrapping to [-pi, pi].

    When a joint physically rotates through the ±pi boundary, the raw angle
    jumps by ~2π.  np.unwrap detects these jumps and makes the sequence
    continuous.  After unwrapping, _wrap_to_pi brings values back to [-pi, pi]
    without introducing artificial discontinuities.
    """
    result = values.copy()
    for j in joint_indices:
        if j < values.shape[1]:
            result[:, j] = np.unwrap(values[:, j])
    return result


def _parse_indices(value: str) -> list[int]:
    if not value.strip():
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Input dir containing .hdf5 episodes")
    parser.add_argument("--out", required=True, help="Output dataset root path (must not exist unless --overwrite)")
    parser.add_argument(
        "--repo-id",
        default="local/realman_collected",
        help="Logical LeRobot dataset id, e.g. local/realman_collected",
    )
    parser.add_argument("--task", default="teleop realman imitation", help="Task text stored for each frame")
    parser.add_argument("--fps", type=int, default=30, help="Dataset FPS metadata")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Keep every Nth frame/action after loading. Use with --fps to match the effective control rate.",
    )
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional cap for quick testing")
    parser.add_argument("--min-steps", type=int, default=60, help="Skip episodes shorter than this")
    parser.add_argument(
        "--min-action-std",
        type=float,
        default=0.01,
        help="Skip near-static episodes with too little action variance",
    )
    parser.add_argument(
        "--min-qpos-std",
        type=float,
        default=0.01,
        help="Skip near-static episodes with too little state variance",
    )
    parser.add_argument(
        "--min-gripper-range",
        type=float,
        default=0.1,
        help="Skip episodes where gripper (action[-1]) range is below this (no grasp/release).",
    )
    parser.add_argument(
        "--wrap-joint-indices",
        default="0,1,2,3,4,5,6",
        help="Comma-separated qpos/action joint indices to canonicalize to [-pi, pi].",
    )
    parser.add_argument(
        "--no-wrap-joints",
        action="store_true",
        help="Disable joint angle canonicalization.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete output dir if it already exists")
    parser.add_argument(
        "--relative",
        action="store_true",
        help="Deprecated alias for --action-mode episode_relative.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("absolute", "episode_relative", "current_delta"),
        default="absolute",
        help=(
            "Action/state encoding. absolute keeps raw qpos/action; episode_relative subtracts "
            "episode start from qpos/action; current_delta keeps raw qpos state and exports "
            "action[:7] = target_joint[:7] - qpos[:7] while leaving gripper absolute."
        ),
    )
    parser.add_argument(
        "--rgb",
        action="store_true",
        help="Convert BGR images to RGB (RealSense outputs BGR; Pi0.5/PaliGemma expects RGB).",
    )
    args = parser.parse_args()
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.relative and args.action_mode == "absolute":
        args.action_mode = "episode_relative"
    wrap_joint_indices = [] if args.no_wrap_joints else _parse_indices(args.wrap_joint_indices)

    out_dir = Path(args.out)
    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f"Output already exists: {out_dir}. Use --overwrite to recreate.")

    data_dir = Path(args.data)
    files = sorted([p for p in data_dir.iterdir() if p.suffix in (".h5", ".hdf5", ".hdf")])
    if not files:
        raise RuntimeError(f"No hdf5 files found in: {data_dir}")

    # Probe first valid episode to infer shapes.
    obs_dim = None
    act_dim = None
    image_shape = None
    valid_files = []
    for fp in files:
        try:
            with h5py.File(fp, "r") as f:
                if "action" not in f or "observations" not in f:
                    continue
                obs_grp = f["observations"]
                if "qpos" not in obs_grp and "qvel" not in obs_grp:
                    continue
                if "images" not in obs_grp or "head" not in obs_grp["images"]:
                    continue

                qpos_dim = int(obs_grp["qpos"].shape[1]) if "qpos" in obs_grp else 0
                qvel_dim = int(obs_grp["qvel"].shape[1]) if "qvel" in obs_grp else 0
                obs_dim = qpos_dim + qvel_dim
                act_dim = int(f["action"].shape[1])
                image_shape = tuple(int(x) for x in obs_grp["images"]["head"].shape[1:])
                valid_files.append(fp)
        except Exception:
            continue

    if obs_dim is None or act_dim is None or image_shape is None:
        raise RuntimeError(
            "No valid episode with action + observations/(qpos|qvel) + observations/images/head found."
        )

    if args.max_episodes is not None:
        valid_files = valid_files[: args.max_episodes]
    n_episodes = len(valid_files)
    if n_episodes == 0:
        raise RuntimeError("No valid episodes to convert.")

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (obs_dim,),
            "names": _names("state", obs_dim),
        },
        "action": {
            "dtype": "float32",
            "shape": (act_dim,),
            "names": _names("action", act_dim),
        },
        "observation.images.head": {
            "dtype": "image",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
    }

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=out_dir,
        use_videos=False,
    )

    try:
        converted = 0
        skipped = 0
        for epi, fp in enumerate(valid_files):
            try:
                with h5py.File(fp, "r") as f:
                    obs_grp = f["observations"]
                    qpos = np.asarray(obs_grp["qpos"][:], dtype=np.float32) if "qpos" in obs_grp else None
                    qvel = np.asarray(obs_grp["qvel"][:], dtype=np.float32) if "qvel" in obs_grp else None
                    act = np.asarray(f["action"][:], dtype=np.float32)
                    img = np.asarray(obs_grp["images"]["head"][:], dtype=np.uint8)

                    if args.rgb:
                        img = img[..., ::-1].copy()  # BGR -> RGB

                    if wrap_joint_indices:
                        # Unwrap joint angles to ensure continuity, then do NOT
                        # force-wrap to [-pi, pi] — wrapping can introduce
                        # artificial 360° jumps when the physical joint crosses
                        # the ±pi boundary (raw arm readings can exceed ±180°).
                        valid_qpos_indices = [idx for idx in wrap_joint_indices if qpos is not None and idx < qpos.shape[1]]
                        valid_action_indices = [idx for idx in wrap_joint_indices if idx < act.shape[1]]
                        if valid_qpos_indices:
                            qpos[:, valid_qpos_indices] = _unwrap_joints(qpos[:, valid_qpos_indices], list(range(len(valid_qpos_indices))))
                        if valid_action_indices:
                            act[:, valid_action_indices] = _unwrap_joints(act[:, valid_action_indices], list(range(len(valid_action_indices))))

                    # Action encodings:
                    # - episode_relative removes start-pose variance but still
                    #   asks the policy to output an episode-frame target.
                    # - current_delta asks the policy for the next correction
                    #   from the current robot state, which is better matched
                    #   to closed-loop deployment.
                    if args.action_mode == "episode_relative" and qpos is not None:
                        start_qpos = qpos[0].copy()
                        qpos = qpos - start_qpos
                        act = act - start_qpos
                    elif args.action_mode == "current_delta" and qpos is not None:
                        arm_dim = min(7, qpos.shape[1], act.shape[1])
                        act = act.copy()
                        act[:, :arm_dim] = act[:, :arm_dim] - qpos[:, :arm_dim]

                    if args.frame_stride > 1:
                        if qpos is not None:
                            qpos = qpos[:: args.frame_stride]
                        if qvel is not None:
                            qvel = qvel[:: args.frame_stride]
                        act = act[:: args.frame_stride]
                        img = img[:: args.frame_stride]

                    parts = [x for x in (qpos, qvel) if x is not None]
                    obs = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]

                    T = min(obs.shape[0], act.shape[0], img.shape[0])
                    if T <= 0:
                        print(f"[skip] {fp.name}: empty episode")
                        skipped += 1
                        continue

                    # Drop low-quality trajectories that strongly bias policy to trivial behavior.
                    if T < args.min_steps:
                        print(f"[skip] {fp.name}: too short (T={T} < {args.min_steps})")
                        skipped += 1
                        continue
                    if float(np.std(act[:T])) < args.min_action_std:
                        print(
                            f"[skip] {fp.name}: low action std "
                            f"({float(np.std(act[:T])):.6f} < {args.min_action_std})"
                        )
                        skipped += 1
                        continue
                    if float(np.std(obs[:T, : act.shape[1]])) < args.min_qpos_std:
                        print(
                            f"[skip] {fp.name}: low state std "
                            f"({float(np.std(obs[:T, : act.shape[1]])):.6f} < {args.min_qpos_std})"
                        )
                        skipped += 1
                        continue
                    if args.min_gripper_range > 0 and act.shape[1] >= 8:
                        grip_range = float(np.max(act[:T, 7]) - np.min(act[:T, 7]))
                        if grip_range < args.min_gripper_range:
                            print(
                                f"[skip] {fp.name}: no gripper variation "
                                f"(range={grip_range:.4f} < {args.min_gripper_range})"
                            )
                            skipped += 1
                            continue

                    for t in range(T):
                        dataset.add_frame(
                            {
                                "observation.state": obs[t],
                                "action": act[t],
                                "observation.images.head": img[t],
                                "task": args.task,
                            }
                        )
                    dataset.save_episode()
                    converted += 1
            except Exception as e:
                print(f"[skip] {fp.name}: {e}")

            if (epi + 1) % 10 == 0 or (epi + 1) == n_episodes:
                print(f"[progress] scanned {epi + 1}/{n_episodes}, converted {converted}, skipped {skipped}")
    finally:
        dataset.finalize()

    print(f"\nDone. LeRobot dataset created at: {out_dir}")
    print("Train example:")
    print(
        "  lerobot-train --policy.type smolvla "
        f"--dataset.repo_id {args.repo_id} "
        f"--dataset.root {out_dir} "
        "--output_dir training/checkpoints/smolvla --job_name smolvla_realman --batch_size 8 --steps 20000"
    )


if __name__ == "__main__":
    main()
