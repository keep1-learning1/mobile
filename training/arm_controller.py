"""Reliable ArmController for SmolVLA policy deployment on RealMan robot.

Key fixes vs run_smolvla_realman_demo.py:
1. Validates camera frames are not black/stale before inference
2. Properly matches training data format (state=16 dims, image=[0,1] float32 CHW)
3. Adds comprehensive debug logging
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies import make_policy, make_pre_post_processors
from multiprocessing import shared_memory

from real.demo_interface import DemoInterface, ArmEndpoint, ImageStream


def to_numpy_action(action_out):
    """Extract first step from action chunk: (B, chunk, dim) -> (dim,)."""
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]  # (B, chunk_size, action_dim)
    elif arr.ndim == 2:
        arr = arr[0]      # (B, action_dim)
    return arr.astype(np.float32)


class ArmController:
    """Simplified controller running SmolVLA policy on RealMan robot."""

    # Training data seed pose (episode 0, frame 0 joint angles in degrees)
    SEED_JOINT_DEG = np.array([16.9, 9.6, -5.2, 104.8, -7.1, 29.7, -122.3], dtype=np.float32)
    SEED_GRIPPER = 0.9  # open gripper

    def __init__(
        self,
        policy_path: str,
        dataset_root: str = "training/lerobot_dataset/realman_collected_wrap_clean",
        config_path: str = "real/config.yml",
    ):
        self.policy_path = Path(policy_path)
        self.dataset_root = Path(dataset_root)

        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Initialize robot interface
        hand_cfg = self.config.get("hand", {})
        motion_cfg = self.config.get("motion", {})

        img_shape = (480, 640, 3)
        self.shm = shared_memory.SharedMemory(
            create=True, size=int(np.prod(img_shape) * np.uint8().itemsize)
        )

        left_endpoint = None
        arms_cfg = self.config.get("arms", {})
        if "left" in arms_cfg:
            host_port = arms_cfg["left"]
            if ":" in host_port:
                host, port = host_port.split(":")
                left_endpoint = ArmEndpoint(host=host, port=int(port))

        head_stream = None
        streams_cfg = self.config.get("streams", {})
        if "head" in streams_cfg:
            head_cfg = streams_cfg["head"]
            head_stream = ImageStream(
                address=head_cfg.get("address", head_cfg) if isinstance(head_cfg, dict) else head_cfg,
                topic=head_cfg.get("topic") if isinstance(head_cfg, dict) else None,
                shape=img_shape,
                shm=self.shm,
            )

        self.realman = RealManInterface(
            left_arm=left_endpoint,
            right_arm=None,
            head_stream=head_stream,
            linear_speed=motion_cfg.get("linear_speed", 10),
            blend_radius=motion_cfg.get("blend_radius", 0),
            trajectory_connect=motion_cfg.get("trajectory_connect", 0),
            enable_hands=hand_cfg.get("enable", True),
            hand_scale=hand_cfg.get("scale", 9000),
            camera_to_arm_base=self.config.get("camera_to_arm_base"),
        )

        # Load policy
        self._load_policy()

        # Control parameters
        self.max_joint_delta = 0.03
        self.rate_hz = 10.0

    def _load_policy(self):
        cfg = PreTrainedConfig.from_pretrained(self.policy_path)
        cfg.pretrained_path = self.policy_path
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg.use_amp = False

        # Get dataset repo_id
        info_path = self.dataset_root / "meta" / "info.json"
        with open(info_path, "r") as f:
            meta = json.load(f)
        repo_id = meta.get("repo_id", "local/realman_collected_wrap_clean")

        ds_meta = LeRobotDatasetMetadata(repo_id, root=self.dataset_root)
        self.policy = make_policy(cfg=cfg, ds_meta=ds_meta)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=str(self.policy_path),
            preprocessor_overrides={
                "device_processor": {"device": str(cfg.device)},
                "rename_observations_processor": {"rename_map": {}},
            },
            dataset_stats=ds_meta.stats,
        )
        self.policy.eval()
        self.policy.reset()
        print(f"[ArmController] Policy loaded from {self.policy_path}")
        print(f"[ArmController] Device: {cfg.device}")

    def _move_to_seed_pose(self, seed_joint_rad: np.ndarray, seed_gripper: float, rate_hz: float = 10.0):
        """Smooth linear interpolation from current joint position to seed pose."""
        current = self.realman._get_current_joints()
        if current is None:
            raise RuntimeError("Failed to read current robot joints for seed move!")
        current = np.asarray(current, dtype=np.float32)
        left_indices = self.realman._joint_index_map.get("left", list(range(7)))
        current = current[left_indices]

        dist = float(np.max(np.abs(seed_joint_rad - current)))
        steps = max(60, int(dist / 0.05 * 2))  # at least ~6s
        print(f"[ArmController] Moving to seed pose ({steps} steps, {steps/rate_hz:.1f}s)...")
        print(f"[ArmController]   Current (deg): {np.round(np.rad2deg(current), 1)}")
        print(f"[ArmController]   Target  (deg): {np.round(np.rad2deg(seed_joint_rad), 1)}")

        self.realman._send_hand_command("left", np.array([seed_gripper], dtype=np.float32))
        for i in range(steps):
            alpha = float(i + 1) / float(steps)
            interp = (1.0 - alpha) * current + alpha * seed_joint_rad
            self.realman._send_arm_command("left", interp.astype(np.float32))
            time.sleep(1.0 / rate_hz)
        # Ensure final position
        self.realman._send_arm_command("left", seed_joint_rad.astype(np.float32))
        self.realman._send_hand_command("left", np.array([seed_gripper], dtype=np.float32))
        time.sleep(0.5)
        print("[ArmController] Seed pose reached.")

    def run_episode(
        self,
        task: str = "pick up turtle toy and place into paper box, then return home",
        max_seconds: float = 120.0,
        debug_every: int = 20,
    ):
        print(f"[ArmController] Starting episode. Task: {task}")
        print(f"[ArmController] Press Ctrl+C to stop")

        # Move arm to a known seed pose within training distribution BEFORE inference
        seed_rad = np.deg2rad(self.SEED_JOINT_DEG)
        self._move_to_seed_pose(seed_rad, self.SEED_GRIPPER)

        # Now read the actual joint state after the move (should be near seed)
        home_joint_full = self.realman._get_current_joints()
        if home_joint_full is None:
            raise RuntimeError("Failed to read robot joints after seed move!")
        home_joint_full = np.asarray(home_joint_full, dtype=np.float32)
        left_indices = self.realman._joint_index_map.get("left", list(range(7)))
        home_joint = home_joint_full[left_indices].copy()
        print(f"[ArmController] Verified joint after seed (deg): {np.round(np.rad2deg(home_joint), 1)}")

        prev_joint_cmd = home_joint.copy()
        last_gripper = self.SEED_GRIPPER
        prev_time = time.time()

        step_idx = 0
        episode_start = time.time()
        stale_frame_count = 0

        try:
            while True:
                now = time.time()
                if now - episode_start > max_seconds:
                    print("[ArmController] Max duration reached.")
                    break

                # Read camera frame
                frame = np.ndarray((480, 640, 3), dtype=np.uint8, buffer=self.shm.buf).copy()

                # CRITICAL FIX: Validate frame is not black/stale
                frame_std = float(frame.std())
                if frame_std < 3.0:
                    stale_frame_count += 1
                    if stale_frame_count == 1 or stale_frame_count % 50 == 0:
                        print(
                            f"[ArmController][WARN] Stale/black camera frame (std={frame_std:.1f}). "
                            f"Check image server! Count: {stale_frame_count}"
                        )
                    if stale_frame_count > 5:
                        print("[ArmController][ERROR] Too many stale frames. Stopping.")
                        break
                    time.sleep(0.1)
                    continue
                stale_frame_count = 0

                # Read current joint positions
                joints_full = self.realman._get_current_joints()
                if joints_full is None:
                    joints = prev_joint_cmd.copy()
                else:
                    joints = np.asarray(joints_full, dtype=np.float32)[left_indices].copy()

                # Construct observation state: [qpos(8), qvel(8)] = 16 dims
                qpos = np.concatenate([joints, np.array([last_gripper], dtype=np.float32)])
                qvel = np.zeros_like(qpos, dtype=np.float32)
                obs_state = np.concatenate([qpos, qvel], axis=0).astype(np.float32)

                # Image: uint8(H,W,C) -> float32(C,H,W) in [0, 1]
                img_chw = np.transpose(frame, (2, 0, 1)).astype(np.float32) / 255.0

                # Build observation dict
                obs = {
                    "observation.state": torch.from_numpy(obs_state).unsqueeze(0),
                    "observation.images.head": torch.from_numpy(img_chw).unsqueeze(0),
                    "task": [task],
                }

                # Run inference
                with torch.no_grad():
                    proc = self.preprocessor(obs)
                    action_raw = self.policy.select_action(proc)
                    action = self.postprocessor(action_raw)

                action = to_numpy_action(action)

                raw_joint = action[:7].astype(np.float32)
                raw_gripper = float(np.clip(action[7], 0.0, 1.0))

                # Clamp delta
                delta = raw_joint - prev_joint_cmd
                delta = np.clip(delta, -self.max_joint_delta, self.max_joint_delta)
                joint_cmd = prev_joint_cmd + delta

                # Safety bounds
                joint_cmd = np.clip(joint_cmd, -3.14, 3.14)
                joint_cmd = np.clip(joint_cmd, home_joint - 2.0, home_joint + 2.0)

                # Send to robot
                self.realman._send_arm_command("left", joint_cmd)
                self.realman._send_hand_command("left", np.array([raw_gripper], dtype=np.float32))

                step_idx += 1
                if debug_every > 0 and step_idx % debug_every == 0:
                    max_delta = float(np.max(np.abs(joint_cmd - prev_joint_cmd)))
                    print(
                        f"[ArmController] step={step_idx:4d} | "
                        f"raw_joint(deg)={np.round(np.rad2deg(raw_joint), 1)} | "
                        f"cmd_joint(deg)={np.round(np.rad2deg(joint_cmd), 1)} | "
                        f"max_delta={max_delta:.4f} rad | "
                        f"grip={raw_gripper:.3f} | "
                        f"frame_std={frame_std:.1f}"
                    )

                prev_joint_cmd = joint_cmd
                last_gripper = raw_gripper
                prev_time = now

                elapsed = time.time() - now
                time.sleep(max(0.0, 1.0 / self.rate_hz - elapsed))

        except KeyboardInterrupt:
            print("\n[ArmController] Episode stopped by user.")
        finally:
            print("[ArmController] Returning to home...")
            current = self.realman._get_current_joints()
            if current is not None:
                current = np.asarray(current, dtype=np.float32)[left_indices]
                steps = int(4.0 * self.rate_hz)
                for i in range(steps):
                    alpha = (i + 1) / steps
                    interp = (1 - alpha) * current + alpha * home_joint
                    self.realman._send_arm_command("left", interp)
                    self.realman._send_hand_command("left", np.array([1.0], dtype=np.float32))
                    time.sleep(1.0 / self.rate_hz)
            print("[ArmController] Done.")

    def close(self):
        self.realman.end()
        self.shm.close()
        self.shm.unlink()
        print("[ArmController] Resources cleaned up.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-path", default="training/checkpoints/smolvla_ft_wrap/checkpoints/030000/pretrained_model")
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--config", default="real/config.yml")
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument("--debug-every", type=int, default=20)
    args = parser.parse_args()

    controller = ArmController(
        policy_path=args.policy_path,
        dataset_root=args.dataset_root,
        config_path=args.config,
    )
    try:
        controller.run_episode(
            task=args.task,
            max_seconds=args.max_seconds,
            debug_every=args.debug_every,
        )
    finally:
        controller.close()


class LightweightArmController:
    """Thin wrapper around DemoInterface for joint-level control.

    Uses the lightweight ``real.demo_interface.DemoInterface`` which has
    no pinocchio/IK/vuer dependencies.  Provides a minimal interface for
    run_demo.py: read joints, send joint cmds, send hand cmds, clean shutdown.
    """

    def __init__(
        self,
        arm_ip: str = "192.168.1.20",
        arm_port: int = 8080,
        enable_hand: bool = True,
        hand_scale: int = 1000,
        img_shape: tuple = (480, 640, 3),
        shm: shared_memory.SharedMemory | None = None,
        image_server_address: str = "192.168.1.20",
        image_server_port: int = 5555,
        image_server_topic: str = "head",
    ):
        self._enable_hand = enable_hand
        left_endpoint = ArmEndpoint(host=arm_ip, port=arm_port)

        head_stream = None
        if shm is not None and img_shape is not None:
            head_stream = ImageStream(
                address=f"{image_server_address}:{image_server_port}",
                topic=image_server_topic,
                shape=img_shape,
                shm=shm,
            )

        self._realman = DemoInterface(
            left_arm=left_endpoint,
            head_stream=head_stream,
            enable_hands=enable_hand,
            hand_scale=hand_scale,
        )

    def get_current_joints(self) -> np.ndarray | None:
        joints = self._realman._get_current_joints()
        if joints is None:
            return None
        return np.asarray(joints, dtype=np.float32)

    def send_joint_command(self, joints: np.ndarray) -> None:
        self._realman._send_arm_command("left", np.asarray(joints, dtype=np.float32))

    def send_hand_command(self, grip: float | np.ndarray) -> None:
        if not self._enable_hand:
            return
        grip_val = float(grip) if isinstance(grip, np.ndarray) else grip
        self._realman._send_hand_command("left", np.array([grip_val], dtype=np.float32))

    def shutdown(self) -> None:
        self._realman.end()


if __name__ == "__main__":
    main()
