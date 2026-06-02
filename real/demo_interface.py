"""Lightweight RealMan interface for policy demo (no IK/pinocchio dependency).

This is a stripped-down version of RealManInterface that keeps only the methods
needed by run_smolvla_realman_demo.py.  It does NOT import ik_compute_copy or
pinocchio, so it works in environments that only have lerobot + torch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Optional, Tuple

import numpy as np

from real.Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
from real.hand_controller import ArmModbusGateway

# ImageClient is imported from the local real/ copy which has NO vuer/pinocchio dependency.
_ImageClient = None
try:
    from real.image_client import ImageClient as _ImageClient
except Exception:
    try:
        import importlib
        _img_client_mod = importlib.import_module("teleop.image_server.image_client")
        _ImageClient = _img_client_mod.ImageClient
    except Exception:
        pass


@dataclass
class ArmEndpoint:
    host: str
    port: int


@dataclass
class ImageStream:
    address: str
    shape: Tuple[int, int, int]
    topic: Optional[str] = None
    shm: shared_memory.SharedMemory = None


class DemoInterface:
    """Minimal RealMan driver for smolvla demo (joint-space only, no IK)."""

    def __init__(
        self,
        left_arm: Optional[ArmEndpoint] = None,
        head_stream: Optional[ImageStream] = None,
        *,
        enable_hands: bool = True,
        hand_control_mode: str = "modbus_hand",
        hand_scale: int = 9000,
        hand_open_position: int = 0,
        hand_closed_position: int = 9000,
        gripper_open_position: int = 1000,
        gripper_closed_position: int = 1,
        gripper_timeout: int = 0,
        **kwargs,  # accept but ignore IK/motion params from RealManInterface config
    ) -> None:
        self.enable_hands = enable_hands
        self.hand_control_mode = (hand_control_mode or "modbus_hand").lower()
        self.hand_scale = max(1, hand_scale)
        self.hand_open_position = int(hand_open_position)
        self.hand_closed_position = int(hand_closed_position)
        self.gripper_open_position = max(1, int(gripper_open_position))
        self.gripper_closed_position = max(1, int(gripper_closed_position))
        self.gripper_timeout = max(0, int(gripper_timeout))

        # Arm SDK
        self.single_left_arm = None
        if left_arm is not None:
            self.single_left_arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            self.single_left_arm.rm_create_robot_arm(left_arm.host, left_arm.port)
            print(
                f"[DemoInterface] Connected to left arm at {left_arm.host}:{left_arm.port}"
            )

        # Hand (Modbus gateway)
        self._hand_gateway = None
        if enable_hands and self.hand_control_mode == "modbus_hand" and left_arm is not None:
            gateway = ArmModbusGateway(left_arm.host, left_arm.port)
            if gateway.connect():
                if gateway.setup_tool_modbus():
                    gateway.apply_default_hand_profile()
                    self._hand_gateway = gateway
                    print("[DemoInterface] Hand Modbus gateway initialized")
                else:
                    print("[DemoInterface] Failed to setup Modbus mode for hand")
                    gateway.disconnect()
            else:
                print("[DemoInterface] Failed to connect hand Modbus gateway")

        # Camera (lazy import to avoid pulling in vuer)
        self.img_client = None
        if head_stream is not None:
            if _ImageClient is None:
                raise RuntimeError(
                    "ImageClient unavailable: vuer/pinocchio not installed in this environment"
                )
            # Parse "host:port" from address string (e.g. "127.0.0.1:5555")
            addr = head_stream.address
            if ":" in addr:
                host, port_str = addr.rsplit(":", 1)
                port = int(port_str)
            else:
                host = addr
                port = 5555

            self.img_client = _ImageClient(
                tv_img_shape=head_stream.shape,
                tv_img_shm_name=head_stream.shm.name,
                server_address=host,
                port=port,
            )
            import threading
            self.image_receive_thread = threading.Thread(
                target=self.img_client.receive_process,
                daemon=True,
            )
            self.image_receive_thread.start()
            print(f"[DemoInterface] Image stream client started ({head_stream.address})")

        self._last_hand_time = 0.0
        self._last_hand_pos = -1

    # ------------------------------------------------------------------
    # Public API (mirrors the subset used by the demo)
    # ------------------------------------------------------------------

    _joint_index_map = {"left": [0, 1, 2, 3, 4, 5, 6], "right": []}

    def _send_arm_command(self, arm: str, joint_targets: np.ndarray) -> None:
        if arm != "left" or self.single_left_arm is None:
            return
        joint_deg = np.rad2deg(np.asarray(joint_targets, dtype=float)).tolist()
        ret = self.single_left_arm.rm_movej_canfd(joint_deg, False, 0, 0, 0)
        if ret != 0:
            print(
                f"[DemoInterface] rm_movej_canfd failed: ret={ret}, "
                f"joint_deg={np.round(joint_deg, 3)}"
            )

    def _send_hand_command(self, arm: str, qpos: np.ndarray) -> None:
        if arm != "left":
            return
        try:
            val = float(qpos[0]) if isinstance(qpos, (np.ndarray, list)) else float(qpos)
        except (TypeError, ValueError):
            return

        normalized = max(0.0, min(1.0, val))
        target = self._map_hand_target(normalized)
        now = time.time()

        if abs(target - self._last_hand_pos) < 100:
            return
        if now - self._last_hand_time < 0.1:
            return

        self._last_hand_time = now
        self._last_hand_pos = target

        if self.hand_control_mode == "modbus_hand" and self._hand_gateway is not None:
            print(
                f"[DemoInterface] Gripper: normalized={normalized:.3f}, target={target}"
            )
            self._hand_gateway.set_gripper_position(target)
        elif self.hand_control_mode == "native_gripper" and self.single_left_arm is not None:
            target_int = self._map_hand_target(normalized)
            ret = self.single_left_arm.rm_set_gripper_position(
                target_int, False, self.gripper_timeout
            )
            if ret != 0:
                print(f"[DemoInterface] Native gripper command failed: ret={ret}")

    def _get_current_joints(self) -> Optional[np.ndarray]:
        if self.single_left_arm is None:
            return None
        ret, info = self.single_left_arm.rm_get_current_arm_state()
        if ret != 0:
            print(f"[DemoInterface] rm_get_current_arm_state failed: ret={ret}")
            return None
        joint = info.get("joint")
        if joint is None:
            return None
        return np.deg2rad(np.asarray(joint, dtype=float))

    def end(self) -> None:
        if self._hand_gateway is not None:
            try:
                self._hand_gateway.close_tool_modbus()
            finally:
                self._hand_gateway.disconnect()
            self._hand_gateway = None
        self.single_left_arm = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _map_hand_target(self, normalized_qpos: float) -> int:
        if self.hand_control_mode == "modbus_hand":
            open_pos = self.hand_open_position
            closed_pos = self.hand_closed_position
        else:
            open_pos = self.gripper_open_position
            closed_pos = self.gripper_closed_position
        target = int(round(closed_pos + (open_pos - closed_pos) * normalized_qpos))
        return int(np.clip(target, min(open_pos, closed_pos), max(open_pos, closed_pos)))
