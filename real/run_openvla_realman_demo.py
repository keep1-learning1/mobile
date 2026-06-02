"""Run an OpenVLA policy on RealMan for a pick-place-home demo.

OpenVLA differences from Pi0.5:
- Vision+language only (NO state/proprioception input)
- Image[t] -> absolute action[t+1] prediction (next-step)
- RGB input (BGR camera -> RGB conversion)
- Actions denormalized via q01/q99 dataset statistics
"""
from __future__ import annotations

import argparse
import json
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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Register OpenVLA HF classes before loading
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

_OPENVLA_ROOT = REPO_ROOT / "training" / "openvla"
if str(_OPENVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(_OPENVLA_ROOT))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

AutoConfig.register("openvla", OpenVLAConfig)
AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

try:
    from real.realman_interface import ArmEndpoint, ImageStream, RealManInterface
except ImportError:
    from real.demo_interface import ArmEndpoint, ImageStream, DemoInterface as RealManInterface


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


def build_image_stream(arg: Optional[str], shape: tuple, shm: shared_memory.SharedMemory) -> Optional[ImageStream]:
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


def get_openvla_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run OpenVLA policy on RealMan (pick -> place -> home)")
    parser.add_argument("--config", default="real/config.yml", help="RealMan connection config")
    parser.add_argument(
        "--model-path",
        default="training/checkpoints/openvla_realman_delta/merged",
        help="Path to fine-tuned OpenVLA model (merged weights)",
    )
    parser.add_argument(
        "--action-mode",
        default="delta_joint",
        choices=["absolute", "delta_joint", "command_delta"],
        help=(
            "delta_joint: current_joint + predicted delta; "
            "command_delta: prev command + predicted delta; "
            "absolute: full absolute action"
        ),
    )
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
    parser.add_argument("--pick-approach-steps", type=int, default=20, help="Steps to descend before closing gripper in pick phase")
    parser.add_argument("--hold-steps", type=int, default=6)
    parser.add_argument("--release-steps", type=int, default=6)
    parser.add_argument("--home-seconds", type=float, default=4.0)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.03)
    parser.add_argument("--delta-scale", type=float, default=1.0, help="Scale predicted joint deltas before execution")
    parser.add_argument(
        "--delta-deadband-rad",
        type=float,
        default=0.0,
        help="Zero out predicted joint deltas with abs(value) below this threshold.",
    )
    parser.add_argument("--ema-alpha", type=float, default=0.3, help="EMA smoothing factor for actions (lower=smoother)")
    parser.add_argument("--gripper-hysteresis", type=int, default=5, help="Consecutive frames required to switch gripper state")
    parser.add_argument("--pick-descent-bias", type=float, default=0.012, help="Per-step downward bias on joint2 during pick phase (rad)")
    parser.add_argument(
        "--max-home-deviation-rad",
        type=float,
        default=2.5,
        help="Clamp each joint around home pose +/- this value (safety bound).",
    )
    parser.add_argument("--disable-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run inference and logging without sending arm/hand commands")
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--gripper-close", type=float, default=0.0)
    parser.add_argument("--min-image-std", type=float, default=3.0)
    parser.add_argument("--debug-every", type=int, default=20)
    parser.add_argument("--show-camera", action="store_true")
    parser.add_argument(
        "--camera-debug-path",
        default="/tmp/openvla_camera_debug.jpg",
        help="Where to save a camera debug frame if --show-camera cannot open a GUI window.",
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

    # Load OpenVLA model
    model_path = Path(args.model_path)
    print(f"[OpenVLA] Loading model from {model_path}...")
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
    vla = AutoModelForVision2Seq.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to("cuda")

    # Load dataset statistics for action denormalization
    stats_file = model_path / "dataset_statistics.json"
    if stats_file.exists():
        with open(stats_file, "r") as f:
            vla.norm_stats = json.load(f)
        print(f"[OpenVLA] Loaded dataset statistics from {stats_file}")
        # Per-joint safety bounds from dataset Q01/Q99 with margin. In delta
        # mode these are delta stats, so absolute joint bounds are set after
        # reading the home pose.
        ds_stats = vla.norm_stats.get("realman", vla.norm_stats)
        q01 = np.array(ds_stats["action"]["q01"], dtype=np.float32)
        q99 = np.array(ds_stats["action"]["q99"], dtype=np.float32)
    else:
        raise FileNotFoundError(f"dataset_statistics.json not found in {model_path}")

    vla.eval()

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
    if args.action_mode in {"delta_joint", "command_delta"}:
        joint_lower = home_joint - args.max_home_deviation_rad
        joint_upper = home_joint + args.max_home_deviation_rad
    else:
        joint_lower = q01[:7] - 0.3
        joint_upper = q99[:7] + 0.3

    prev_joint_cmd = home_joint.copy()
    grip_cmd = float(args.gripper_open)
    camera_gui_available = bool(args.show_camera)
    camera_debug_saved = False
    step_idx = 0

    print("[Demo] Running OpenVLA. Type 'q' + Enter to stop.")
    print(f"[Demo] Task: {args.task}")

    # Wait for image stream
    print("[Demo] Waiting for valid camera frames...")
    img_wait_start = time.time()
    IMG_WAIT_TIMEOUT = 15.0
    while not stop_event.is_set() and (time.time() - img_wait_start) < IMG_WAIT_TIMEOUT:
        frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
        frame_std = float(frame.std())
        frame_max = float(frame.max())
        if frame_std > args.min_image_std and frame_max > 10:
            print(f"[Demo] Image stream ready! (std={frame_std:.1f}, max={frame_max:.0f})")
            break
        time.sleep(0.5)
    else:
        if not stop_event.is_set():
            print(f"[Demo][err] Timed out waiting for camera frames.")
            realman.end()
            shm.close()
            shm.unlink()
            return 1

    loop_start = time.time()

    try:
        while not stop_event.is_set():
            now = time.time()

            frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
            if frame.ndim != 3 or frame.shape[-1] != 3:
                time.sleep(1.0 / args.rate_hz)
                continue

            frame_std = float(frame.std())
            if frame_std < args.min_image_std:
                time.sleep(0.05)
                continue

            # BGR -> RGB (RealSense outputs BGR, model expects RGB)
            frame_rgb = frame[..., ::-1].copy()

            # Camera debug window
            if args.show_camera and camera_gui_available:
                display = frame.copy()
                h, w = display.shape[:2]
                cv2.rectangle(display, (0, 0), (w, 30), (128, 128, 128), -1)
                cv2.putText(display, f"step={step_idx}",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display, f"grip={grip_cmd:.2f}",
                            (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                try:
                    cv2.imshow("OpenVLA Camera View (BGR)", display)
                    cv2.waitKey(1)
                except cv2.error as exc:
                    camera_gui_available = False
                    if not camera_debug_saved:
                        cv2.imwrite(args.camera_debug_path, display)
                        camera_debug_saved = True
                    print(
                        "[Demo][warn] OpenCV GUI display is unavailable; "
                        f"saved camera debug frame to {args.camera_debug_path}. "
                        f"Continuing without --show-camera. ({exc})"
                    )

            # Max time: go home
            if now - loop_start > args.max_seconds:
                print("[Demo] Max duration reached. Returning home.")
                current_full = realman._get_current_joints()
                if current_full is None:
                    current = prev_joint_cmd.copy()
                else:
                    current = np.asarray(current_full, dtype=np.float32)[left_joint_indices].copy()
                interpolate_to_home(
                    realman, current, home_joint,
                    seconds=args.home_seconds, rate_hz=args.rate_hz,
                    gripper_open=args.gripper_open,
                )
                print("[Demo] Done: returned to home.")
                break

            # Build prompt and run inference
            prompt = get_openvla_prompt(args.task)
            inputs = processor(prompt, Image.fromarray(frame_rgb).convert("RGB")).to("cuda", dtype=torch.bfloat16)

            with torch.no_grad():
                action = vla.predict_action(**inputs, unnorm_key="realman", do_sample=False)

            # action: 8D. For delta_joint mode: [:7]=arm delta, [7]=gripper absolute.
            # For absolute mode: [:7]=absolute joint, [7]=gripper absolute.
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().float().numpy()
            else:
                action = np.asarray(action, dtype=np.float32)
            if action.ndim == 1:
                action = action[np.newaxis, :]
            action = action[0].astype(np.float32)

            if action.size < 8:
                raise RuntimeError(f"Action dim is {action.size}, expected >= 8.")

            if args.action_mode in {"delta_joint", "command_delta"}:
                # Read current joint state, add predicted delta
                if args.action_mode == "command_delta":
                    current_joint = prev_joint_cmd.copy()
                else:
                    current_full = realman._get_current_joints()
                    if current_full is None:
                        current_joint = prev_joint_cmd.copy()
                    else:
                        current_joint = np.asarray(current_full, dtype=np.float32)[left_joint_indices].copy()

                pred_delta = action[:7].astype(np.float32)
                if args.delta_deadband_rad > 0:
                    pred_delta = np.where(np.abs(pred_delta) < args.delta_deadband_rad, 0.0, pred_delta)
                exec_delta = np.clip(
                    pred_delta * args.delta_scale,
                    -args.max_joint_delta_rad,
                    args.max_joint_delta_rad,
                )
                joint_cmd = current_joint + exec_delta
                joint_cmd = np.clip(joint_cmd, joint_lower, joint_upper)
                grip_cmd = float(np.clip(float(action[7]), 0.0, 1.0))
            else:
                raw_joint = action[:7].astype(np.float32)
                joint_cmd = clamp_action(prev_joint_cmd, raw_joint, args.max_joint_delta_rad)
                joint_cmd = np.clip(joint_cmd, joint_lower, joint_upper)
                grip_cmd = float(np.clip(float(action[7]), 0.0, 1.0))

            if not args.dry_run:
                realman._send_arm_command("left", joint_cmd)
            if not args.disable_gripper and not args.dry_run:
                realman._send_hand_command("left", np.array([grip_cmd], dtype=np.float32))

            step_idx += 1
            if args.debug_every > 0 and (step_idx % args.debug_every == 0):
                max_delta = float(np.max(np.abs(action[:7])))
                if args.action_mode in {"delta_joint", "command_delta"}:
                    delta_dbg = np.round(pred_delta, 4).tolist()
                    exec_dbg = np.round(exec_delta, 4).tolist()
                    cur_dbg = np.round(current_joint, 3).tolist()
                    cmd_dbg = np.round(joint_cmd, 3).tolist()
                else:
                    delta_dbg = np.round(action[:7], 4).tolist()
                    exec_dbg = []
                    cur_dbg = []
                    cmd_dbg = np.round(joint_cmd, 3).tolist()
                print(
                    "[Demo][dbg] "
                    f"step={step_idx} mode={args.action_mode} "
                    f"action_max={max_delta:.4f} "
                    f"grip={grip_cmd:.2f} img_std={frame_std:.1f} "
                    f"pred_delta={delta_dbg} exec_delta={exec_dbg} "
                    f"current={cur_dbg} cmd={cmd_dbg}"
                )

            prev_joint_cmd = joint_cmd
            time.sleep(max(0.0, 1.0 / args.rate_hz))

    except KeyboardInterrupt:
        print("[Demo] KeyboardInterrupt received. Exiting safely...")
    finally:
        stop_event.set()
        realman.end()
        shm.close()
        shm.unlink()
        if args.show_camera and camera_gui_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
