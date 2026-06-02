"""Run the base (un-finetuned) SmolVLA model on RealMan for comparison.

Uses the original SmolVLA architecture (state in prefix) with lerobot/smolvla_base.
"""

from __future__ import annotations

import argparse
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

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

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
    parser = argparse.ArgumentParser(description="Run base SmolVLA (no fine-tuning) on RealMan")
    parser.add_argument("--config", default="real/config.yml", help="RealMan connection config")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--disable-gripper", action="store_true")
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--home-seconds", type=float, default=4.0)
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--debug-every", type=int, default=10)
    parser.add_argument("--min-image-std", type=float, default=3.0)
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.05)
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(device).eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path="lerobot/smolvla_base",
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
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

    prev_joint_cmd = home_joint.copy()
    last_gripper = float(args.gripper_open)
    prev_time = time.time()

    step_idx = 0

    print("[Demo] Running base SmolVLA (no fine-tuning). Type 'q' + Enter to stop.")
    print(f"[Demo] Task: {args.task}")

    # Wait for valid camera frames
    print("[Demo] Waiting for valid camera frames...")
    img_wait_start = time.time()
    IMG_WAIT_TIMEOUT = 15.0
    while not stop_event.is_set() and (time.time() - img_wait_start) < IMG_WAIT_TIMEOUT:
        frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
        frame_std = float(frame.std())
        frame_max = float(frame.max())
        elapsed = time.time() - img_wait_start
        print(f"[Demo][img-wait] {elapsed:.1f}s: std={frame_std:.1f}, max={frame_max:.0f}")
        if frame_std > args.min_image_std and frame_max > 10:
            print(f"[Demo] Image stream ready! (std={frame_std:.1f})")
            break
        time.sleep(0.5)
    else:
        if not stop_event.is_set():
            print("[Demo][err] Timed out waiting for camera frames.")
            realman.end()
            shm.close()
            shm.unlink()
            return 1

    try:
        while not stop_event.is_set():
            now = time.time()
            if now - img_wait_start > args.max_seconds:
                print("[Demo] Max duration reached. Returning home...")
                current_full = realman._get_current_joints()
                if current_full is not None:
                    current = np.asarray(current_full, dtype=np.float32)[left_joint_indices].copy()
                else:
                    current = prev_joint_cmd.copy()
                interpolate_to_home(
                    realman, current, home_joint,
                    seconds=args.home_seconds, rate_hz=args.rate_hz,
                    gripper_open=args.gripper_open,
                )
                break

            frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
            if frame.ndim != 3 or frame.shape[-1] != 3:
                time.sleep(1.0 / args.rate_hz)
                continue

            frame_std = float(frame.std())
            if frame_std < args.min_image_std:
                time.sleep(0.05)
                continue

            joints_full = realman._get_current_joints()
            if joints_full is None:
                joints = prev_joint_cmd.copy()
            else:
                joints = np.asarray(joints_full, dtype=np.float32)[left_joint_indices].copy()

            dt = max(1e-3, now - prev_time)
            qpos = np.concatenate([joints, np.array([last_gripper], dtype=np.float32)])
            qvel = np.zeros_like(qpos, dtype=np.float32)
            obs_state = np.concatenate([qpos, qvel], axis=0).astype(np.float32)

            # Base model expects 3 cameras: camera1, camera2, camera3
            # We only have "head", so we map head->camera1 and use dummy for others
            img_chw = frame.transpose(2, 0, 1).astype(np.float32) / 255.0

            # Create dummy (all-zeros) image for missing cameras to match base model's 3-camera config
            dummy_img = np.zeros_like(img_chw, dtype=np.float32)

            obs = {
                "observation.state": torch.from_numpy(obs_state).unsqueeze(0),
                "observation.images.camera1": torch.from_numpy(img_chw).unsqueeze(0),
                "observation.images.camera2": torch.from_numpy(dummy_img).unsqueeze(0),
                "observation.images.camera3": torch.from_numpy(dummy_img).unsqueeze(0),
                "task": [args.task],
            }

            # Base model outputs 6-dim actions (trained for different robot).
            # Use raw sample_actions to get 32-dim padded output, take first 8 dims.
            proc = preprocessor(obs)
            images, img_masks = policy.prepare_images(proc)
            state_padded = policy.prepare_state(proc)
            lang_tokens = proc[f"{OBS_LANGUAGE_TOKENS}"]
            lang_masks = proc[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

            with torch.no_grad():
                actions = policy.model.sample_actions(
                    images, img_masks, lang_tokens, lang_masks, state_padded,
                )
            # actions: (B, chunk_size, max_action_dim=32), take first 8 dims
            act_arr = actions[0, 0, :8].detach().to("cpu").float().numpy()

            raw_joint = act_arr[:7]
            raw_gripper = float(np.clip(act_arr[7], 0.0, 1.0)) if act_arr.size >= 8 else float(args.gripper_open)

            # Clamp joint delta for safety
            delta = np.clip(raw_joint - prev_joint_cmd, -args.max_joint_delta_rad, args.max_joint_delta_rad)
            joint_cmd = prev_joint_cmd + delta
            joint_cmd = np.clip(joint_cmd, -3.14, 3.14)

            grip_cmd = float(np.clip(raw_gripper, 0.0, 1.0))

            realman._send_arm_command("left", joint_cmd)
            if not args.disable_gripper:
                realman._send_hand_command("left", np.array([grip_cmd], dtype=np.float32))

            step_idx += 1
            if args.debug_every > 0 and step_idx % args.debug_every == 0:
                print(
                    f"[Demo][dbg] step={step_idx} "
                    f"joint={joint_cmd[0]:.2f},{joint_cmd[1]:.2f},{joint_cmd[2]:.2f} "
                    f"grip={grip_cmd:.3f} act_range=[{act_arr.min():.3f},{act_arr.max():.3f}]"
                )

            prev_joint_cmd = joint_cmd
            last_gripper = grip_cmd
            prev_time = now
            time.sleep(max(0.0, 1.0 / args.rate_hz))
    except KeyboardInterrupt:
        print("[Demo] KeyboardInterrupt received.")
    finally:
        stop_event.set()
        realman.end()
        shm.close()
        shm.unlink()

    return 0


if __name__ == "__main__":
    sys.exit(main())
