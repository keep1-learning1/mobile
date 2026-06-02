"""Launch RealMan SmolVLA demo (pick turtle -> place box -> return home)."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def _find_latest_policy(checkpoint_root: Path) -> Path:
    candidates = sorted(checkpoint_root.glob("checkpoints/*/pretrained_model"), key=lambda p: p.parent.name)
    if not candidates:
        raise FileNotFoundError(
            f"No pretrained_model found under: {checkpoint_root}\n"
            "Please run training first, or pass --policy-path explicitly."
        )
    return candidates[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SmolVLA demo on real robot.")
    parser.add_argument("--config", default="real/config.yml")
    parser.add_argument("--policy-path", default=None, help="Path to pretrained_model directory.")
    parser.add_argument("--checkpoint-root", default="training/checkpoints/smolvla_ft_wrap")
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--dataset-repo-id", default="local/realman_collected_wrap_clean")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument(
        "--task",
        default="pick up turtle toy and place into paper box, then return home",
        help="Task text (must match training).",
    )
    parser.add_argument("--close-threshold", type=float, default=0.35)
    parser.add_argument("--open-threshold", type=float, default=0.75)
    parser.add_argument("--home-seconds", type=float, default=4.0)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.03)
    parser.add_argument("--max-home-deviation-rad", type=float, default=2.0)
    parser.add_argument("--disable-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.policy_path:
        policy_path = Path(args.policy_path)
    else:
        try:
            policy_path = _find_latest_policy(Path(args.checkpoint_root))
        except FileNotFoundError:
            if not args.dry_run:
                raise
            policy_path = Path(args.checkpoint_root) / "checkpoints/XXXXX/pretrained_model"
            print("[warn] checkpoint not found, using placeholder policy path for dry-run.")

    if not args.dry_run and not policy_path.exists():
        raise FileNotFoundError(f"Policy path does not exist: {policy_path}")

    cmd = [
        sys.executable,
        "real/run_smolvla_realman_demo.py",
        "--config",
        args.config,
        "--policy-path",
        str(policy_path),
        "--dataset-root",
        args.dataset_root,
        "--dataset-repo-id",
        args.dataset_repo_id,
        "--rate-hz",
        str(args.rate_hz),
        "--max-seconds",
        str(args.max_seconds),
        "--task",
        args.task,
        "--close-threshold",
        str(args.close_threshold),
        "--open-threshold",
        str(args.open_threshold),
        "--home-seconds",
        str(args.home_seconds),
        "--max-joint-delta-rad",
        str(args.max_joint_delta_rad),
        "--max-home-deviation-rad",
        str(args.max_home_deviation_rad),
    ]
    if args.disable_gripper:
        cmd.append("--disable-gripper")

    print(f"[policy] {policy_path}")
    print("[cmd] " + " ".join(shlex.quote(x) for x in cmd))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
