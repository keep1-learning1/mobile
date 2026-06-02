"""Run a Pi0.5 policy on RealMan for a full pick-place-home demo.

Pi0.5 differences from SmolVLA:
- BGR→RGB conversion at camera input (training used --rgb)
- Absolute state input; relative encoding handled by preprocessor internally
- State discretized to 0-255 text tokens via PaliGemma tokenizer
- Shared attention at every layer → cannot bypass images
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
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
    parser = argparse.ArgumentParser(description="Run Pi0.5 policy on RealMan (pick -> place -> home)")
    parser.add_argument("--config", default="real/config.yml", help="RealMan connection config")
    parser.add_argument(
        "--policy-path",
        default="training/checkpoints/pi05_ft/checkpoints/003000/pretrained_model",
        help="Path to Pi0.5 pretrained_model directory",
    )
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_pi05")
    parser.add_argument("--dataset-repo-id", default="local/realman_pi05")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument(
        "--task",
        default="pick up turtle toy and place into paper box, then return home",
        help="Task text (must match training).",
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
        "--max-home-deviation-rad",
        type=float,
        default=2.0,
        help="Clamp each joint around home pose +/- this value (safety bound).",
    )
    parser.add_argument("--disable-gripper", action="store_true", help="Do not send gripper commands")
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--gripper-close", type=float, default=0.0)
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
        "--show-camera",
        action="store_true",
        help="Open an OpenCV window showing the camera feed with model action overlay.",
    )
    args = parser.parse_args(argv)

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

    policy_dir = Path(args.policy_path)
    cfg = PreTrainedConfig.from_pretrained(policy_dir)
    cfg.pretrained_path = policy_dir
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.use_amp = False

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    policy = make_policy(cfg=cfg, ds_meta=ds_meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_dir),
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

    left_joint_indices = realman._joint_index_map.get("left", list(range(7)))

    home_joint_full = realman._get_current_joints()
    if home_joint_full is None:
        raise RuntimeError("Failed to read initial robot joints.")
    home_joint_full = np.asarray(home_joint_full, dtype=np.float32)
    home_joint = home_joint_full[left_joint_indices].copy()

    # Deployment start reference for relative state encoding.
    # Training data was exported with --relative (state = qpos - episode_start).
    # At inference we must match: state = current_qpos - deploy_start_qpos.
    deploy_start_qpos = np.concatenate(
        [home_joint, np.array([args.gripper_open], dtype=np.float32)]
    )

    prev_joint_cmd = home_joint.copy()
    last_gripper = float(args.gripper_open)
    prev_time = time.time()

    phase = "pick"
    phase_start = time.time()
    close_count = 0
    open_count = 0
    step_idx = 0

    print("[Demo] Running Pi0.5. Type 'q' + Enter to stop.")
    print(f"[Demo] Task: {args.task}")
    print(f"[Demo] Deploy start qpos: {np.round(deploy_start_qpos, 3)}")

    # ------------------------------------------------------------------
    # Wait for image stream
    # ------------------------------------------------------------------
    print("[Demo] Waiting for valid camera frames...")
    img_wait_start = time.time()
    IMG_WAIT_TIMEOUT = 15.0
    while not stop_event.is_set() and (time.time() - img_wait_start) < IMG_WAIT_TIMEOUT:
        frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
        frame_std = float(frame.std())
        frame_max = float(frame.max())
        elapsed = time.time() - img_wait_start
        print(
            f"[Demo][img-wait] {elapsed:.1f}s: "
            f"shape={frame.shape}, min={frame.min():.0f}, max={frame_max:.0f}, "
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

            # Training data was exported with --relative:
            #   state = concat(qpos - episode_start, qvel)
            # At inference, match by using deploy_start as reference.
            relative_qpos = qpos - deploy_start_qpos
            qvel = np.zeros_like(qpos, dtype=np.float32)
            obs_state = np.concatenate([relative_qpos, qvel], axis=0).astype(np.float32)

            # Pi0.5 was trained on RGB (converted from BGR via --rgb).
            # Camera outputs BGR → convert to RGB.
            frame_rgb = frame[..., ::-1].copy()  # BGR -> RGB

            # --- Camera window for visual debugging ---
            if args.show_camera:
                display = frame.copy()  # BGR for OpenCV
                h, w = display.shape[:2]
                # Phase banner
                colors = {"pick": (0, 200, 0), "place": (0, 140, 255), "home": (200, 0, 0)}
                banner_color = colors.get(phase, (128, 128, 128))
                cv2.rectangle(display, (0, 0), (w, 30), banner_color, -1)
                cv2.putText(display, f"PHASE: {phase.upper()} | step={step_idx}",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                # Gripper state
                cv2.putText(display, f"grip={last_gripper:.2f}",
                            (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.imshow("Pi0.5 Camera View (BGR)", display)
                cv2.waitKey(1)

            # Pi0.5 expects [0, 1] float32, channels-first.
            img_chw = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0  # (3, H, W)

            obs = {
                "observation.state": torch.from_numpy(obs_state).unsqueeze(0),  # (B, D)
                "observation.images.head": torch.from_numpy(img_chw).unsqueeze(0),  # (B, C, H, W)
                "task": [args.task],  # batched task text
            }

            with torch.no_grad():
                proc = preprocessor(obs)
                action = policy.select_action(proc)
                action = postprocessor(action)
            action = to_numpy_action(action)
            if action.size < 8:
                raise RuntimeError(f"Policy action dim is {action.size}, expected >= 8.")

            # Postprocessor output is relative to deploy_start_qpos
            # (because we fed relative state as input).
            # Convert back to absolute for robot execution.
            raw_joint = deploy_start_qpos[:7] + action[:7].astype(np.float32)
            raw_gripper = float(np.clip(deploy_start_qpos[7] + float(action[7]), 0.0, 1.0))

            joint_cmd = clamp_action(
                prev_joint_cmd, raw_joint, args.max_joint_delta_rad,
            )
            grip_cmd = float(np.clip(raw_gripper, 0.0, 1.0))

            # Safety: keep joints near startup posture.
            joint_cmd = np.clip(
                joint_cmd,
                home_joint - args.max_home_deviation_rad,
                home_joint + args.max_home_deviation_rad,
            )

            realman._send_arm_command("left", joint_cmd)
            if not args.disable_gripper:
                realman._send_hand_command("left", np.array([grip_cmd], dtype=np.float32))

            step_idx += 1
            if args.debug_every > 0 and (step_idx % args.debug_every == 0):
                frame_std = float(frame.std())
                max_raw_delta = float(np.max(np.abs(raw_joint - prev_joint_cmd)))
                max_cmd_delta = float(np.max(np.abs(joint_cmd - prev_joint_cmd)))
                print(
                    "[Demo][dbg] "
                    f"phase={phase} step={step_idx} "
                    f"raw_dmax={max_raw_delta:.4f} cmd_dmax={max_cmd_delta:.4f} "
                    f"grip={grip_cmd:.3f} img_std={frame_std:.1f}"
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
            prev_time = now
            time.sleep(max(0.0, 1.0 / args.rate_hz))
    except KeyboardInterrupt:
        print("[Demo] KeyboardInterrupt received. Exiting safely...")
    finally:
        stop_event.set()
        realman.end()
        shm.close()
        shm.unlink()
        if args.show_camera:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
