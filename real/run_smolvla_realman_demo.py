"""Run a smolvla policy on RealMan for a full pick-place-home demo.

Pipeline:
1) pick phase: close gripper to grasp target object
2) place phase: open gripper to release into the box
3) home phase: interpolate back to the initial robot posture

This script reuses the existing RealManInterface transport and image stream setup.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import yaml
from multiprocessing import shared_memory

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies import make_policy, make_pre_post_processors

try:
    from real.realman_interface import ArmEndpoint, ImageStream, RealManInterface
    _HAS_IK = True
except ImportError:
    from real.demo_interface import ArmEndpoint, ImageStream, DemoInterface as RealManInterface
    _HAS_IK = False


def parse_host_port(value: Optional[str]) -> Optional[Tuple[str, int]]:
    if not value:
        return None
    host, port = value.rsplit(":", 1)
    return host, int(port)


def build_arm_endpoint(arg: Optional[str]) -> Optional[ArmEndpoint]:
    host_port = parse_host_port(arg)
    if host_port is None:
        return None
    host, port = host_port
    return ArmEndpoint(host=host, port=port)


def build_image_stream(arg: Optional[str], shape: tuple[int, int, int], shm: shared_memory.SharedMemory) -> Optional[ImageStream]:
    if not arg:
        return None
    if "#" in arg:
        address, topic = arg.split("#", 1)
    else:
        address, topic = arg, None
    return ImageStream(address=address, topic=topic, shape=shape, shm=shm)


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def clamp_action(
    prev: np.ndarray,
    raw: np.ndarray,
    max_delta_rad: float,
    joint_min: np.ndarray | None = None,
    joint_max: np.ndarray | None = None,
) -> np.ndarray:
    delta = np.clip(raw - prev, -max_delta_rad, max_delta_rad)
    result = prev + delta
    if joint_min is not None and joint_max is not None:
        result = np.clip(result, joint_min, joint_max)
    else:
        result = np.clip(result, -3.14, 3.14)
    return result


def to_numpy_action(action_out: Any) -> np.ndarray:
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]  # (B, chunk_size, action_dim) -> (action_dim,)
    elif arr.ndim == 2:
        arr = arr[0]      # (B, action_dim) -> (action_dim,)
    return arr.astype(np.float32)


def infer_dataset_from_train_config(policy_path: str) -> tuple[str | None, str | None]:
    train_config_path = Path(policy_path) / "train_config.json"
    if not train_config_path.exists():
        return None, None
    try:
        train_config = json.loads(train_config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Demo][warn] Could not read {train_config_path}: {exc}")
        return None, None
    dataset_cfg = train_config.get("dataset") or {}
    return dataset_cfg.get("root"), dataset_cfg.get("repo_id")


def interpolate_to_home(
    realman: RealManInterface,
    start_joint: np.ndarray,
    home_joint: np.ndarray,
    *,
    seconds: float,
    rate_hz: float,
    gripper_open: float,
) -> None:
    steps = max(1, int(seconds * rate_hz))
    for i in range(steps):
        alpha = float(i + 1) / float(steps)
        j = (1.0 - alpha) * start_joint + alpha * home_joint
        realman._send_arm_command("left", j)
        realman._send_hand_command("left", np.array([gripper_open], dtype=np.float32))
        time.sleep(1.0 / rate_hz)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run smolvla policy on RealMan (pick -> place -> home)")
    parser.add_argument("--config", default="real/config.yml", help="RealMan connection config")
    parser.add_argument(
        "--policy-path",
        default="training/checkpoints/smolvla_ft_wrap2/checkpoints/030000/pretrained_model",
        help="Path to pretrained_model directory (contains config.json/model.safetensors)",
    )
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--dataset-repo-id", default=None)
    parser.add_argument(
        "--action-encoding",
        choices=("relative", "absolute", "current_delta"),
        default="relative",
        help="How the policy action/state was encoded during export. Must match the dataset used for training.",
    )
    parser.add_argument(
        "--image-color",
        choices=("bgr", "rgb"),
        default="bgr",
        help="Color order expected by the trained policy. Use rgb for datasets exported with --rgb.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run inference and logging without sending robot commands.")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument(
        "--task",
        default="pick up turtle toy and place into paper box, then return home",
        help="Task text used throughout the episode (must match training).",
    )
    parser.add_argument("--close-threshold", type=float, default=0.35)
    parser.add_argument("--open-threshold", type=float, default=0.75)
    parser.add_argument("--min-pick-seconds", type=float, default=1.5)
    parser.add_argument("--min-place-seconds", type=float, default=1.5)
    parser.add_argument("--hold-steps", type=int, default=6)
    parser.add_argument("--release-steps", type=int, default=6)
    parser.add_argument("--home-seconds", type=float, default=4.0)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.03)
    parser.add_argument(
        "--clamp-reference",
        choices=("current", "previous"),
        default="current",
        help=(
            "Reference used for per-step joint delta clamp. 'current' is safer for real robot "
            "closed-loop execution; 'previous' reproduces the old command-integrating behavior."
        ),
    )
    parser.add_argument(
        "--max-home-deviation-rad",
        type=float,
        default=2.0,
        help="Clamp each joint around home pose +/- this value (safety bound).",
    )
    parser.add_argument("--disable-gripper", action="store_true", help="Do not send gripper commands")
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--gripper-close", type=float, default=0.0)
    parser.add_argument(
        "--use-zero-qvel",
        dest="use_zero_qvel",
        action="store_true",
        default=True,
        help="Use zero qvel to match training data distribution.",
    )
    parser.add_argument(
        "--use-live-qvel",
        dest="use_zero_qvel",
        action="store_false",
        help="Use real-time finite-difference qvel.",
    )
    parser.add_argument(
        "--min-image-std",
        type=float,
        default=3.0,
        help="Warn when incoming camera frame looks static/blank (std below this threshold).",
    )
    parser.add_argument(
        "--debug-every",
        type=int,
        default=20,
        help="Print debug info every N control steps.",
    )
    parser.add_argument(
        "--zero-state",
        action="store_true",
        help="Feed zero state to the model (for policies trained with state_dropout=1.0).",
    )
    args = parser.parse_args(argv)

    inferred_dataset_root, inferred_dataset_repo_id = infer_dataset_from_train_config(args.policy_path)
    if args.dataset_root is None:
        args.dataset_root = inferred_dataset_root or "training/lerobot_dataset/realman_collected_wrap_clean"
    if args.dataset_repo_id is None:
        args.dataset_repo_id = inferred_dataset_repo_id or "local/realman_collected_wrap_clean"
    print(f"[Demo] Dataset metadata: repo_id={args.dataset_repo_id}, root={args.dataset_root}")

    policy_dir = Path(args.policy_path)
    if not policy_dir.exists():
        print(f"[Demo][err] Policy path does not exist: {policy_dir}")
        print("[Demo][hint] Use a checkpoint directory that contains pretrained_model/config.json.")
        return 1
    if not (policy_dir / "config.json").exists():
        print(f"[Demo][err] Missing config.json under policy path: {policy_dir}")
        print("[Demo][hint] Did you mean .../checkpoints/005000/pretrained_model ?")
        return 1

    settings = load_config(args.config)
    hand_cfg = settings.get("hand", {})
    motion_cfg = settings.get("motion", {})
    transform_cfg = settings.get("camera_to_arm_base")

    img_shape = (480, 640, 3)
    shm = shared_memory.SharedMemory(create=True, size=np.prod(img_shape) * np.uint8().itemsize)

    left_endpoint = build_arm_endpoint(settings.get("arms", {}).get("left"))
    head_stream = build_image_stream(settings.get("streams", {}).get("head"), img_shape, shm)

    realman = RealManInterface(
        left_arm=left_endpoint,
        right_arm=None,
        head_stream=head_stream,
        linear_speed=motion_cfg.get("linear_speed", 10),
        blend_radius=motion_cfg.get("blend_radius", 0),
        trajectory_connect=motion_cfg.get("trajectory_connect", 0),
        enable_hands=hand_cfg.get("enable", True),
        hand_scale=hand_cfg.get("scale", 9000),
        camera_to_arm_base=transform_cfg,
    )

    cfg = PreTrainedConfig.from_pretrained(policy_dir)
    cfg.pretrained_path = policy_dir
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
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

    stop_event = threading.Event()

    def key_listener() -> None:
        while not stop_event.is_set():
            cmd = input().strip().lower()
            if cmd in {"q", "quit", "stop"}:
                print("[Demo] Stop requested by user.")
                stop_event.set()
                return

    threading.Thread(target=key_listener, daemon=True).start()

    # Extract left-arm joint indices from the full 12-joint state returned by RealManInterface.
    left_joint_indices = realman._joint_index_map.get("left", list(range(7)))

    home_joint_full = realman._get_current_joints()
    if home_joint_full is None:
        raise RuntimeError("Failed to read initial robot joints.")
    home_joint_full = np.asarray(home_joint_full, dtype=np.float32)
    home_joint = home_joint_full[left_joint_indices].copy()

    # Record deployment start pose (joints + gripper) for relative encoding.
    # The model was trained on state/action relative to episode start, so at
    # deployment we subtract this reference to match the training distribution.
    deploy_start_qpos = np.concatenate(
        [home_joint, np.array([args.gripper_open], dtype=np.float32)]
    )

    # ----- Load per-joint action limits from model stats -----
    # Relative models store action limits relative to episode start; absolute
    # models store absolute joint targets. Current-delta models store per-step
    # corrections, so those stats are not absolute joint bounds.
    joint_min = None
    joint_max = None
    try:
        import safetensors
        stats_path = Path(args.policy_path) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        if stats_path.exists():
            tensors = safetensors.safe_open(str(stats_path), "pt")
            act_min = tensors.get_tensor("action.min").numpy()
            act_max = tensors.get_tensor("action.max").numpy()
            action_min = act_min[:7].astype(np.float32) - 0.1
            action_max = act_max[:7].astype(np.float32) + 0.1
            if args.action_encoding == "relative":
                joint_min = deploy_start_qpos[:7] + action_min
                joint_max = deploy_start_qpos[:7] + action_max
                print("[Demo] Loaded relative joint limits, converted to absolute:")
            elif args.action_encoding == "absolute":
                joint_min = action_min
                joint_max = action_max
                print("[Demo] Loaded absolute joint limits from action stats:")
            else:
                print("[Demo] Loaded current-delta action stats; using per-step clamp + home safety only:")
                for i in range(7):
                    print(f"  Joint {i} delta stats: [{action_min[i]:+.3f}, {action_max[i]:+.3f}]")
            if joint_min is not None and joint_max is not None:
                for i in range(7):
                    print(f"  Joint {i}: [{joint_min[i]:+.2f}, {joint_max[i]:+.2f}]")
    except Exception as e:
        print(f"[Demo][warn] Could not load per-joint limits from stats: {e}")

    prev_joint_cmd = home_joint.copy()
    last_gripper = float(args.gripper_open)
    prev_state = np.concatenate([home_joint, np.array([last_gripper], dtype=np.float32)])
    prev_time = time.time()

    phase = "pick"
    phase_start = time.time()
    close_count = 0
    open_count = 0
    step_idx = 0

    print("[Demo] Running. Type 'q' + Enter to stop.")
    print(f"[Demo] Task: {args.task}")
    print("[Demo] Phase = PICK")

    # ------------------------------------------------------------------
    # Wait for image stream to deliver real frames before starting control
    # ------------------------------------------------------------------
    print("[Demo] Waiting for valid camera frames...")
    img_wait_start = time.time()
    IMG_WAIT_TIMEOUT = 15.0
    while not stop_event.is_set() and (time.time() - img_wait_start) < IMG_WAIT_TIMEOUT:
        frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
        frame_std = float(frame.std())
        frame_min = float(frame.min())
        frame_max = float(frame.max())
        elapsed = time.time() - img_wait_start
        print(
            f"[Demo][img-wait] {elapsed:.1f}s: "
            f"shape={frame.shape}, min={frame_min:.0f}, max={frame_max:.0f}, "
            f"std={frame_std:.1f}"
        )
        if frame_std > args.min_image_std and frame_max > 10:
            print(f"[Demo] Image stream ready! (std={frame_std:.1f}, max={frame_max:.0f})")
            break
        time.sleep(0.5)
    else:
        if not stop_event.is_set():
            print(
                "[Demo][err] Timed out waiting for camera frames. "
                "Ensure the image server is running and accessible. "
                f"Config streams.head = {settings.get('streams', {}).get('head')}"
            )
            realman.end()
            shm.close()
            shm.unlink()
            return 1

    try:
        while not stop_event.is_set():
            now = time.time()
            if now - phase_start > args.max_seconds and phase != "home":
                print("[Demo] Max duration reached. Switching to HOME.")
                phase = "home"

            frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
            if frame.ndim != 3 or frame.shape[-1] != 3:
                time.sleep(1.0 / args.rate_hz)
                continue

            frame_std = float(frame.std())
            if frame_std < args.min_image_std:
                stale_count = getattr(args, '_stale_count', 0) + 1
                setattr(args, '_stale_count', stale_count)
                if stale_count > 10:
                    print("[Demo][err] Camera stream appears dead (10 consecutive stale frames). Stopping.")
                    break
                if step_idx % args.debug_every == 0:
                    print(f"[Demo][warn] Skipping stale frame (std={frame_std:.1f} < {args.min_image_std}), count={stale_count}")
                time.sleep(0.05)
                continue
            else:
                setattr(args, '_stale_count', 0)

            joints_full = realman._get_current_joints()
            if joints_full is None:
                joints = prev_joint_cmd.copy()
            else:
                joints = np.asarray(joints_full, dtype=np.float32)[left_joint_indices].copy()

            dt = max(1e-3, now - prev_time)
            qpos = np.concatenate([joints, np.array([last_gripper], dtype=np.float32)])
            if args.zero_state:
                # Model trained with state_dropout=1.0: feed zeros to match training.
                obs_state = np.zeros(16, dtype=np.float32)
            else:
                if args.use_zero_qvel:
                    qvel = np.zeros_like(qpos, dtype=np.float32)
                else:
                    qvel = (qpos - prev_state) / dt
                if args.action_encoding == "relative":
                    qpos_for_model = qpos - deploy_start_qpos
                else:
                    qpos_for_model = qpos
                obs_state = np.concatenate([qpos_for_model, qvel], axis=0).astype(np.float32)

            task_text = args.task
            # SmolVLA expects image tensors in channel-first format.
            if args.image_color == "rgb":
                frame_for_model = frame[..., ::-1].copy()
            else:
                frame_for_model = frame
            img_chw = frame_for_model.transpose(2, 0, 1).astype(np.float32) / 255.0  # (3, H, W)
            obs = {
                # Provide explicit batch dimension for online inference stability.
                "observation.state": torch.from_numpy(obs_state).unsqueeze(0),  # (B, D)
                "observation.images.head": torch.from_numpy(img_chw).unsqueeze(0),  # (B, C, H, W)
                "task": [task_text],  # batched task text
            }

            with torch.no_grad():
                proc = preprocessor(obs)
                action = policy.select_action(proc)
                action = postprocessor(action)
            action = to_numpy_action(action)
            if action.size < 8:
                raise RuntimeError(f"Policy action dim is {action.size}, expected >= 8.")

            if args.action_encoding == "relative":
                raw_joint = deploy_start_qpos[:7] + action[:7].astype(np.float32)
                raw_gripper = float(np.clip(deploy_start_qpos[7] + float(action[7]), 0.0, 1.0))
                pred_delta = raw_joint - joints
            elif args.action_encoding == "current_delta":
                pred_delta = action[:7].astype(np.float32)
                raw_joint = joints + pred_delta
                raw_gripper = float(np.clip(float(action[7]), 0.0, 1.0))
            else:
                raw_joint = action[:7].astype(np.float32)
                raw_gripper = float(np.clip(float(action[7]), 0.0, 1.0))
                pred_delta = raw_joint - joints

            clamp_reference = joints if args.clamp_reference == "current" else prev_joint_cmd
            joint_cmd = clamp_action(
                clamp_reference, raw_joint, args.max_joint_delta_rad,
                joint_min=joint_min, joint_max=joint_max,
            )
            grip_cmd = float(np.clip(raw_gripper, 0.0, 1.0))

            # Safety: keep joints near startup posture unless user explicitly widens this bound.
            joint_cmd = np.clip(
                joint_cmd,
                home_joint - args.max_home_deviation_rad,
                home_joint + args.max_home_deviation_rad,
            )

            if not args.dry_run:
                realman._send_arm_command("left", joint_cmd)
            if not args.disable_gripper and not args.dry_run:
                realman._send_hand_command("left", np.array([grip_cmd], dtype=np.float32))

            step_idx += 1
            if args.debug_every > 0 and (step_idx % args.debug_every == 0):
                frame_std = float(frame.std())
                max_raw_delta = float(np.max(np.abs(pred_delta)))
                max_cmd_delta = float(np.max(np.abs(joint_cmd - clamp_reference)))
                max_track_error = float(np.max(np.abs(prev_joint_cmd - joints)))
                if frame_std < args.min_image_std:
                    print(
                        f"[Demo][warn] camera frame std={frame_std:.2f} is low. "
                        "Image stream may be stale/blank."
                    )
                print(
                    "[Demo][dbg] "
                    f"phase={phase} step={step_idx} enc={args.action_encoding} color={args.image_color} "
                    f"raw_dmax={max_raw_delta:.4f} cmd_dmax={max_cmd_delta:.4f} "
                    f"track_err={max_track_error:.4f} grip={grip_cmd:.3f} "
                    f"action={np.round(action[:8], 4).tolist()}"
                )

            if phase == "pick" and not args.disable_gripper:
                close_count = close_count + 1 if grip_cmd < args.close_threshold else 0
                if close_count >= args.hold_steps and (now - phase_start) >= args.min_pick_seconds:
                    phase = "place"
                    phase_start = time.time()
                    open_count = 0
                    print("[Demo] Phase -> PLACE")
            elif phase == "place" and not args.disable_gripper:
                open_count = open_count + 1 if grip_cmd > args.open_threshold else 0
                if open_count >= args.release_steps and (now - phase_start) >= args.min_place_seconds:
                    phase = "home"
                    print("[Demo] Phase -> HOME")

            if phase == "home":
                if args.dry_run:
                    print("[Demo] Dry-run complete.")
                    break
                current_full = realman._get_current_joints()
                if current_full is None:
                    current = prev_joint_cmd.copy()
                else:
                    current = np.asarray(current_full, dtype=np.float32)[left_joint_indices].copy()
                interpolate_to_home(
                    realman,
                    current,
                    home_joint,
                    seconds=args.home_seconds,
                    rate_hz=args.rate_hz,
                    gripper_open=args.gripper_open,
                )
                print("[Demo] Done: returned to home.")
                break

            prev_joint_cmd = joint_cmd
            last_gripper = grip_cmd
            prev_state = qpos
            prev_time = now
            time.sleep(max(0.0, 1.0 / args.rate_hz))
    except KeyboardInterrupt:
        print("[Demo] KeyboardInterrupt received. Exiting safely...")
    finally:
        stop_event.set()
        realman.end()
        shm.close()
        shm.unlink()

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
