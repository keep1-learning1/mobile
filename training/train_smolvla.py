"""Fine-tune SmolVLA with local collected_data in a reproducible way.

Typical usage (inside a Python>=3.12 venv with lerobot installed):
  python training/train_smolvla.py --rebuild-dataset --steps 20000
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path | None = None, dry_run: bool = False) -> None:
    pretty = " ".join(shlex.quote(x) for x in cmd)
    print(f"[cmd] {pretty}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=cwd, check=True)


def _find_lerobot_train(*, allow_placeholder: bool = False) -> list[str]:
    cli = shutil.which("lerobot-train")
    if cli:
        return [cli]
    if importlib.util.find_spec("lerobot") is not None:
        return [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if allow_placeholder:
        print("[warn] lerobot not found in current env, using placeholder command for dry-run.")
        return ["lerobot-train"]
    raise RuntimeError(
        "Cannot find lerobot training entrypoint.\n"
        "Please create a Python>=3.12 venv and install lerobot first, for example:\n"
        "  VENV_NAME=.venv_smolvla312 PYTHON_BIN=python3.12 bash training/setup_env.sh\n"
    )


def _resolve_policy_path(user_value: str | None, *, from_scratch: bool) -> str | None:
    if from_scratch:
        return None
    if not user_value:
        return "lerobot/smolvla_base"

    path = Path(user_value)
    if path.exists():
        return str(path)

    # Allow HuggingFace repo ids such as "lerobot/smolvla_base".
    if "/" in user_value and not user_value.startswith("."):
        return user_value

    raise FileNotFoundError(f"--policy-path does not exist and does not look like a Hub repo id: {user_value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on local collected_data.")
    parser.add_argument("--collected-data", default="collected_data", help="HDF5 demo directory.")
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--dataset-repo-id", default="local/realman_collected_wrap_clean")
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--output-dir", default="training/checkpoints/smolvla_ft")
    parser.add_argument("--job-name", default="smolvla_realman_turtle_box")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-freq", type=int, default=5000)
    parser.add_argument("--eval-freq", type=int, default=5000)
    parser.add_argument("--log-freq", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=None, help="Override policy.chunk_size.")
    parser.add_argument("--n-action-steps", type=int, default=None, help="Override policy.n_action_steps.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--policy-path",
        default=None,
        help="Base policy checkpoint or Hub repo id. Defaults to lerobot/smolvla_base.",
    )
    parser.add_argument(
        "--pretrained-path",
        default=None,
        help="Deprecated alias for --policy-path.",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Train a fresh SmolVLA config instead of loading a base policy.",
    )
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--fps", type=int, default=30, help="FPS metadata for exported LeRobot dataset.")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Export every Nth frame/action. Pair with --fps, e.g. original 30Hz + stride 3 -> --fps 10.",
    )
    parser.add_argument("--min-steps", type=int, default=60)
    parser.add_argument("--min-action-std", type=float, default=0.01)
    parser.add_argument("--min-qpos-std", type=float, default=0.01)
    parser.add_argument("--min-gripper-range", type=float, default=0.1)
    parser.add_argument("--enable-image-aug", action="store_true", default=True,
                        help="Enable image augmentation during training (brightness, contrast, etc.).")
    parser.add_argument("--no-image-aug", action="store_false", dest="enable_image_aug",
                        help="Disable image augmentation during training.")
    parser.add_argument("--unfreeze-vision", action="store_true",
                        help="Unfreeze vision encoder AND VLM backbone (sets train_expert_only=false). "
                             "Without this, the VLM stays frozen and the model cannot learn visual features. "
                             "WARNING: unfreezes ~15 VLM layers, needs more GPU memory and data to avoid overfitting.")
    parser.add_argument("--state-noise", type=float, default=0.0,
                        help="Gaussian noise std added to normalized state during training. "
                             "Forces the model to rely on vision instead of memorizing state->action mapping. "
                             "Recommended: 0.02-0.10. 0.0 = disabled.")
    parser.add_argument("--state-dropout", type=float, default=0.0,
                        help="Probability of zeroing out the entire state during training. "
                             "Much stronger than state_noise: model MUST use vision when state is dropped. "
                             "Recommended: 0.15-0.30. 0.0 = disabled.")
    parser.add_argument("--policy-repo-id", default=None, help="Optional HuggingFace repo id for push. Pass a value to enable hub push.")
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
            "Dataset action/state encoding. Use current_delta for closed-loop relative joint commands: "
            "action[:7] = target_joint[:7] - current_qpos[:7], gripper stays absolute."
        ),
    )
    parser.add_argument(
        "--rgb",
        action="store_true",
        help="Export camera frames as RGB instead of raw BGR. Recommended for frozen SmolVLM/SmolVLA vision.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    collected_data = Path(args.collected_data)
    if not collected_data.exists():
        raise FileNotFoundError(f"collected_data dir not found: {collected_data}")
    if args.relative and args.action_mode == "absolute":
        args.action_mode = "episode_relative"

    dataset_root = Path(args.dataset_root)
    need_export = args.rebuild_dataset or not (dataset_root / "meta/info.json").exists()

    if need_export:
        export_cmd = [
            sys.executable,
            "-m",
            "training.export_lerobot_dataset",
            "--data",
            str(collected_data),
            "--out",
            str(dataset_root),
            "--repo-id",
            args.dataset_repo_id,
            "--task",
            args.task,
            "--fps",
            str(args.fps),
            "--frame-stride",
            str(args.frame_stride),
            "--min-steps",
            str(args.min_steps),
            "--min-action-std",
            str(args.min_action_std),
            "--min-qpos-std",
            str(args.min_qpos_std),
            "--min-gripper-range",
            str(args.min_gripper_range),
            "--action-mode",
            args.action_mode,
            "--overwrite",
        ]
        if args.max_episodes is not None:
            export_cmd.extend(["--max-episodes", str(args.max_episodes)])
        if args.rgb:
            export_cmd.append("--rgb")
        print("[stage] export lerobot dataset")
        _run(export_cmd, dry_run=args.dry_run)
    else:
        print(f"[stage] reuse dataset: {dataset_root}")

    train_entry = _find_lerobot_train(allow_placeholder=args.dry_run)
    if args.pretrained_path and args.policy_path:
        raise ValueError("Use only one of --policy-path or --pretrained-path.")
    policy_path_arg = args.policy_path or args.pretrained_path
    policy_path = _resolve_policy_path(policy_path_arg, from_scratch=args.from_scratch)
    output_dir = Path(args.output_dir)

    # Clean stale output directory to avoid FileExistsError from lerobot-train
    if output_dir.exists():
        import shutil as _shutil
        _shutil.rmtree(output_dir)
        print(f"[stage] cleaned stale output directory: {output_dir}")

    train_cmd = [
        *train_entry,
        "--dataset.repo_id",
        args.dataset_repo_id,
        "--dataset.root",
        str(dataset_root),
        "--output_dir",
        str(output_dir),
        "--job_name",
        args.job_name,
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--steps",
        str(args.steps),
        "--save_freq",
        str(args.save_freq),
        "--eval_freq",
        str(args.eval_freq),
        "--log_freq",
        str(args.log_freq),
        "--policy.device",
        args.device,
        "--policy.use_amp",
        "false",
        "--wandb.enable",
        "false",
        "--policy.push_to_hub",
        "true" if args.policy_repo_id else "false",
    ]

    if args.enable_image_aug:
        train_cmd.extend([
            "--dataset.image_transforms.enable", "true",
        ])

    if args.chunk_size is not None:
        train_cmd.extend(["--policy.chunk_size", str(args.chunk_size)])
    if args.n_action_steps is not None:
        train_cmd.extend(["--policy.n_action_steps", str(args.n_action_steps)])

    if args.unfreeze_vision:
        train_cmd.extend([
            "--policy.freeze_vision_encoder", "false",
            "--policy.train_expert_only", "false",
        ])
        print("[stage] Vision encoder + VLM backbone will be unfrozen (model can learn visual features).")
        print("[stage] WARNING: this unfreezes ~15 VLM layers. With only 28 episodes, overfitting is likely.")
        print("[stage] Consider: (a) collecting more diverse data, or (b) using a lower learning rate.")
        print("[stage] If OOM, reduce --batch-size to 2 or even 1.")

    if args.state_noise > 0:
        train_cmd.extend([
            "--policy.state_noise", str(args.state_noise),
        ])
        print(f"[stage] State noise enabled: {args.state_noise} (model forced to use vision).")

    if args.state_dropout > 0:
        train_cmd.extend([
            "--policy.state_dropout", str(args.state_dropout),
        ])
        print(f"[stage] State dropout enabled: {args.state_dropout} (model MUST use vision).")

    if policy_path:
        train_cmd.extend(["--policy.type", "smolvla", "--policy.pretrained_path", policy_path])
        print(f"[stage] fine-tune policy from: {policy_path}")
    else:
        train_cmd.extend(["--policy.type", "smolvla"])
        print("[stage] train SmolVLA from scratch")

    repo_id = args.policy_repo_id or "local/none"
    train_cmd.extend(["--policy.repo_id", repo_id])
    if args.policy_repo_id:
        print(f"[stage] push to hub enabled: {args.policy_repo_id}")
    else:
        print("[stage] skip hub push (using placeholder --policy-repo-id)")

    print("[stage] run smolvla fine-tuning")
    _run(train_cmd, dry_run=args.dry_run)
    print("\nDone. Fine-tuning command finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
