"""Teleoperation demo that streams VR input to a RealMan robot backend."""

from __future__ import annotations

import argparse
import enum
import logging
import os
import sys
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from teleop import TeleVisionWrapper
from real.data_storage import ACTSaver
from real.realman_interface import ArmEndpoint, ImageStream, RealManInterface


BINOCULAR = False


class Status(enum.Enum):
    WAITING = 0
    COLLECTING = 1


class VuerTeleop:
    """Map VR wrist pose and pinch distance to arm pose and 1-DoF gripper command."""

    def __init__(
        self,
        config_file_path: str,
        *,
        cert_file: str,
        key_file: str,
        ngrok: bool,
        pinch_close_dist: float = 0.035,
        pinch_open_dist: float = 0.09,
    ):
        del config_file_path  # kept for compatibility with the old CLI surface
        self.resolution = (480, 640)
        self.img_shape = (self.resolution[0], self.resolution[1], 3)
        self.shm = shared_memory.SharedMemory(
            create=True,
            size=np.prod(self.img_shape) * np.uint8().itemsize,
        )
        self.tv_wrapper = TeleVisionWrapper(
            BINOCULAR,
            self.img_shape,
            self.shm.name,
            cert_file=cert_file,
            key_file=key_file,
            ngrok=ngrok,
        )

        # Pinch distance in meters. 1.0=open, 0.0=closed.
        self.min_pinch_dist = float(pinch_close_dist)
        self.max_pinch_dist = float(pinch_open_dist)

    def step(self):
        head_rmat, left_wrist_mat, right_wrist_mat, left_hand_mat, right_hand_mat = (
            self.tv_wrapper.get_data()
        )
        raw_left_hand = self.tv_wrapper.tv.left_hand
        if np.all(raw_left_hand == 0):
            return None, None, None, None, None

        left_pose = np.concatenate(
            [
                left_wrist_mat[:3, 3],
                Rotation.from_matrix(left_wrist_mat[:3, :3]).as_quat(),
            ]
        )
        right_pose = np.concatenate(
            [
                right_wrist_mat[:3, 3],
                Rotation.from_matrix(right_wrist_mat[:3, :3]).as_quat(),
            ]
        )

        def normalize_pinch(dist: float) -> float:
            return float(
                np.clip(
                    (dist - self.min_pinch_dist) / (self.max_pinch_dist - self.min_pinch_dist),
                    0.0,
                    1.0,
                )
            )

        if not np.all(left_hand_mat[0] == left_hand_mat[4]):
            left_dist = np.linalg.norm(left_hand_mat[4] - left_hand_mat[8])
            left_qpos = np.array([normalize_pinch(left_dist)], dtype=np.float32)
        else:
            left_qpos = np.array([1.0], dtype=np.float32)

        if not np.all(right_hand_mat[0] == right_hand_mat[4]):
            right_dist = np.linalg.norm(right_hand_mat[4] - right_hand_mat[8])
            right_qpos = np.array([normalize_pinch(right_dist)], dtype=np.float32)
        else:
            right_qpos = np.array([1.0], dtype=np.float32)

        return head_rmat, left_pose, right_pose, left_qpos, right_qpos


def interpolate_to_home(
    realman: RealManInterface,
    current_joint: np.ndarray,
    home_joint: np.ndarray,
    *,
    seconds: float,
    rate_hz: float,
) -> None:
    """Move back to the recorded home pose without recording that motion."""
    current = np.asarray(current_joint, dtype=np.float32)
    target = np.asarray(home_joint, dtype=np.float32)
    steps = max(1, int(seconds * rate_hz))
    for i in range(steps):
        alpha = float(i + 1) / float(steps)
        joint_cmd = (1.0 - alpha) * current + alpha * target
        realman._dispatch("left", joint_cmd, None)
        time.sleep(1.0 / rate_hz)


def return_home(
    realman: RealManInterface,
    home_joint: np.ndarray | None,
    *,
    seconds: float,
    rate_hz: float,
    gripper_open: float,
) -> None:
    if home_joint is None:
        print("[ReturnHome][warn] 没有记录 home_joint，跳过回 home。")
        realman._send_hand_command("left", np.array([gripper_open], dtype=np.float32))
        return

    current = realman._get_current_joints()
    if current is None:
        print("[ReturnHome][warn] 无法读取当前关节，跳过回 home。")
        realman._send_hand_command("left", np.array([gripper_open], dtype=np.float32))
        return

    left_indices = realman._joint_index_map.get("left", list(range(7)))
    current_left = np.asarray(current, dtype=np.float32)[left_indices]
    print("[ReturnHome] 回到初始位置并松开夹爪...")
    interpolate_to_home(
        realman,
        current_left,
        home_joint,
        seconds=seconds,
        rate_hz=rate_hz,
    )
    realman._dispatch("left", home_joint, None)
    realman._send_hand_command("left", np.array([gripper_open], dtype=np.float32))
    print("[ReturnHome] 完成。")


def parse_host_port(value: Optional[str]) -> Optional[Tuple[str, int]]:
    if not value:
        return None
    try:
        host, port = value.rsplit(":", 1)
        return host, int(port)
    except ValueError as exc:
        raise ValueError(f"invalid host:port string: {value}") from exc


def build_arm_endpoint(arg: Optional[str]) -> Optional[ArmEndpoint]:
    host_port = parse_host_port(arg)
    if host_port is None:
        return None
    host, port = host_port
    return ArmEndpoint(host=host, port=port)


def build_image_stream(
    arg: Optional[str],
    shape: tuple,
    shm: shared_memory.SharedMemory,
) -> Optional[ImageStream]:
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


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="RealMan teleoperation demo")
    parser.add_argument("--config", default="real/config.yml", help="connection config path")
    parser.add_argument(
        "--retarget-config",
        default="teleop/inspire_hand.yml",
        help="retargeting config path",
    )
    parser.add_argument(
        "--ngrok",
        action="store_true",
        help="Run Vuer/OpenTeleVision in ngrok mode. Use with `ngrok http 8012`.",
    )
    parser.add_argument("--cert-file", default="./cert.pem", help="HTTPS certificate for local Vuer mode.")
    parser.add_argument("--key-file", default="./key.pem", help="HTTPS key for local Vuer mode.")
    parser.add_argument("--print-freq", action="store_true", help="print loop frequency")
    parser.add_argument("--data-dir", default="./collected_data", help="Directory to save HDF5 episodes.")
    parser.add_argument("--control-hz", type=float, default=50.0, help="Teleoperation control loop rate.")
    parser.add_argument("--return-home-seconds", type=float, default=5.0)
    parser.add_argument("--return-home-hz", type=float, default=50.0)
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--pinch-close-dist", type=float, default=0.035)
    parser.add_argument("--pinch-open-dist", type=float, default=0.09)
    parser.add_argument("--start-warmup-seconds", type=float, default=5.0)
    parser.add_argument("--safe-left-z-min", type=float, default=0.15)
    parser.add_argument("--safe-left-z-max", type=float, default=0.45)
    parser.add_argument("--max-vr-step-m", type=float, default=0.08)
    parser.add_argument("--max-joint-command-step-deg", type=float, default=3.0)
    parser.add_argument(
        "--no-return-home",
        action="store_true",
        help="Do not automatically return home after saving an episode.",
    )
    parser.add_argument(
        "--allow-missing-ik",
        action="store_true",
        help="Keep running even if the IK solver is unavailable. VR arm commands will not work without IK.",
    )

    args = parser.parse_args(argv)
    settings = load_config(args.config)

    teleoperator = VuerTeleop(
        args.retarget_config,
        cert_file=args.cert_file,
        key_file=args.key_file,
        ngrok=args.ngrok,
        pinch_close_dist=args.pinch_close_dist,
        pinch_open_dist=args.pinch_open_dist,
    )

    arms_cfg = settings.get("arms", {})
    streams_cfg = settings.get("streams", {})
    motion_cfg = settings.get("motion", {})
    hand_cfg = settings.get("hand", {})
    transform_cfg = settings.get("camera_to_arm_base")

    left_endpoint = build_arm_endpoint(arms_cfg.get("left"))
    right_endpoint = build_arm_endpoint(arms_cfg.get("right"))
    head_stream = build_image_stream(
        streams_cfg.get("head"),
        teleoperator.img_shape,
        teleoperator.shm,
    )

    realman = RealManInterface(
        left_arm=left_endpoint,
        right_arm=right_endpoint,
        head_stream=head_stream,
        print_freq=args.print_freq,
        linear_speed=motion_cfg.get("linear_speed", 10),
        blend_radius=motion_cfg.get("blend_radius", 0),
        trajectory_connect=motion_cfg.get("trajectory_connect", 0),
        enable_hands=hand_cfg.get("enable", True),
        hand_scale=hand_cfg.get("scale", 9000),
        hand_open_position=hand_cfg.get("open_position", 0),
        hand_closed_position=hand_cfg.get("closed_position", 9000),
        hand_command_deadband=hand_cfg.get("command_deadband", 80),
        hand_command_min_interval=hand_cfg.get("command_min_interval", 0.04),
        max_joint_command_step_rad=np.deg2rad(args.max_joint_command_step_deg),
        camera_to_arm_base=transform_cfg,
    )

    if getattr(realman, "_ik_solver", None) is None and not args.allow_missing_ik:
        print(
            "[错误] IK solver 不可用，VR 位姿无法转换成机械臂关节命令。\n"
            "请在包含 pinocchio/casadi/IK 依赖的环境中运行采集脚本；"
            "如果你只是调试相机/保存流程，可加 --allow-missing-ik。"
        )
        realman.end()
        teleoperator.shm.close()
        teleoperator.shm.unlink()
        return 1

    left_indices = realman._joint_index_map.get("left", list(range(7)))
    home_joint_full = realman._get_current_joints()
    home_joint = None
    if home_joint_full is not None:
        home_joint = np.asarray(home_joint_full, dtype=np.float32)[left_indices].copy()
        print(f"[Home] 初始关节(deg): {np.round(np.rad2deg(home_joint), 2).tolist()}")
        realman._send_hand_command("left", np.array([args.gripper_open], dtype=np.float32))
    else:
        print("[Home][warn] 启动时暂时无法读取当前关节，将在发送控制前继续尝试记录 home。")

    saver = ACTSaver()
    status = Status.WAITING

    episode_qpos = []
    episode_qvel = []
    episode_action = []
    episode_images = deque()
    returned_home = False
    control_ready_time = 0.0
    warmup_announced = False
    last_sent_left_pose = None
    last_safety_warn_time = 0.0

    print("=========================================")
    print("遥操作已启动！")
    print("请在控制台中输入：")
    print("  's' + 回车 -> 开始录制 (Start)")
    print("  'e' + 回车 -> 结束录制、保存、回 home、退出 (End)")
    print("  'q' + 回车 -> 退出程序 (Quit)")
    print("=========================================")

    stop_event = threading.Event()
    save_requested = threading.Event()

    def key_listener():
        nonlocal status, control_ready_time, warmup_announced, last_sent_left_pose
        while not stop_event.is_set():
            cmd = input().strip().lower()
            if cmd == "s" and status == Status.WAITING:
                status = Status.COLLECTING
                control_ready_time = time.time() + max(0.0, args.start_warmup_seconds)
                warmup_announced = False
                last_sent_left_pose = None
                realman.inti_pose["left"] = None
                realman.inti_pose["right"] = None
                realman._last_joints_solution = None
                print("\n[录制状态]: 🔴 正在录制...")
            elif cmd == "e" and status == Status.COLLECTING:
                status = Status.WAITING
                save_requested.set()
                stop_event.set()
                print("\n[录制状态]: ⚪ 录制停止，准备保存、回 home 并退出...")
            elif cmd == "q":
                if status == Status.COLLECTING:
                    status = Status.WAITING
                    save_requested.set()
                    print("\n[录制状态]: 收到退出请求，先停止并保存当前数据...")
                stop_event.set()
                return

    threading.Thread(target=key_listener, daemon=True).start()

    try:
        while not stop_event.is_set() or save_requested.is_set():
            start_time = time.time()

            if save_requested.is_set() and len(episode_action) > 0:
                print(f"正在处理保存 {len(episode_action)} 帧数据，请稍候...")
                saver.save_episode_once(
                    episode_qpos,
                    episode_qvel,
                    episode_action,
                    episode_images,
                )
                saver.close()

                episode_qpos.clear()
                episode_qvel.clear()
                episode_action.clear()
                episode_images.clear()
                save_requested.clear()

                if not args.no_return_home:
                    return_home(
                        realman,
                        home_joint,
                        seconds=args.return_home_seconds,
                        rate_hz=args.return_home_hz,
                        gripper_open=args.gripper_open,
                    )
                    returned_home = True

                if stop_event.is_set():
                    print("\n[系统状态]: 数据已保存，已回 home，程序退出。")
                    break
                print("\n[系统状态]: 已准备好进行下一次录制。")
                continue
            elif save_requested.is_set():
                save_requested.clear()
                if not args.no_return_home:
                    return_home(
                        realman,
                        home_joint,
                        seconds=args.return_home_seconds,
                        rate_hz=args.return_home_hz,
                        gripper_open=args.gripper_open,
                    )
                    returned_home = True
                if stop_event.is_set():
                    break

            if home_joint is None:
                home_joint_full = realman._get_current_joints()
                if home_joint_full is not None:
                    home_joint = np.asarray(home_joint_full, dtype=np.float32)[left_indices].copy()
                    print(f"[Home] 补记启动关节(deg): {np.round(np.rad2deg(home_joint), 2).tolist()}")
                else:
                    print("[Home][wait] 等待读取启动关节，暂不发送 VR 控制命令...")
                    time.sleep(0.2)
                    continue

            head_rmat, left_pose, right_pose, left_qpos, right_qpos = teleoperator.step()
            if head_rmat is None:
                print("\n[警告]: 无法获取 VR 数据，正在等待...")
                time.sleep(1.0)
                continue

            if status != Status.COLLECTING:
                time_elapsed = time.time() - start_time
                sleep_time = max(0.0, (1 / max(args.control_hz, 1e-6)) - time_elapsed)
                time.sleep(sleep_time)
                continue

            if time.time() < control_ready_time:
                if not warmup_announced:
                    print(f"[Control] 等待 VR 追踪稳定 {args.start_warmup_seconds:.1f}s 后再发送机械臂命令...")
                    warmup_announced = True
                time_elapsed = time.time() - start_time
                sleep_time = max(0.0, (1 / max(args.control_hz, 1e-6)) - time_elapsed)
                time.sleep(sleep_time)
                continue

            safety_now = time.time()
            if left_pose[2] > args.safe_left_z_max or left_pose[2] < args.safe_left_z_min:
                if safety_now - last_safety_warn_time > 1.0:
                    print(
                        f"\n[Safety] 左手高度 {left_pose[2]:.2f}m 超出安全范围 "
                        f"[{args.safe_left_z_min:.2f}, {args.safe_left_z_max:.2f}]，"
                        "本帧不控制机械臂。请把手调整到机械臂当前附近。"
                    )
                    last_safety_warn_time = safety_now
                time_elapsed = time.time() - start_time
                sleep_time = max(0.0, (1 / max(args.control_hz, 1e-6)) - time_elapsed)
                time.sleep(sleep_time)
                continue

            if last_sent_left_pose is not None:
                vr_step = float(np.linalg.norm(left_pose[:3] - last_sent_left_pose))
                if vr_step > args.max_vr_step_m:
                    if safety_now - last_safety_warn_time > 1.0:
                        print(
                            f"\n[Safety] VR 左手位置突变 {vr_step:.3f}m > {args.max_vr_step_m:.3f}m，"
                            "本帧不控制机械臂。请慢慢把手移回机械臂附近。"
                        )
                        last_safety_warn_time = safety_now
                    time_elapsed = time.time() - start_time
                    sleep_time = max(0.0, (1 / max(args.control_hz, 1e-6)) - time_elapsed)
                    time.sleep(sleep_time)
                    continue

            step_result = realman.step(head_rmat, left_pose, right_pose, left_qpos, right_qpos)
            if step_result is not None:
                actual_qpos, target_action = step_result
                last_sent_left_pose = left_pose[:3].copy()
                current_shm_image = np.ndarray(
                    teleoperator.img_shape,
                    dtype=np.uint8,
                    buffer=teleoperator.shm.buf,
                )
                head_image = current_shm_image.copy()

                if status == Status.COLLECTING:
                    if len(episode_action) == 0:
                        data_dir = args.data_dir
                        os.makedirs(data_dir, exist_ok=True)
                        file_name = os.path.join(
                            data_dir,
                            f"episode_{time.strftime('%Y%m%d-%H%M%S')}.hdf5",
                        )
                        saver.create(
                            file_name,
                            state_dim=int(np.asarray(actual_qpos).shape[0]),
                            image_shape=head_image.shape,
                        )

                    episode_qpos.append(actual_qpos)
                    episode_qvel.append(np.zeros_like(actual_qpos))
                    episode_action.append(target_action)
                    episode_images.append(head_image)

            time_elapsed = time.time() - start_time
            sleep_time = max(0.0, (1 / max(args.control_hz, 1e-6)) - time_elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        stop_event.set()
        if status == Status.COLLECTING and len(episode_action) > 0:
            print("\n[录制状态]: KeyboardInterrupt，保存当前数据...")
            saver.save_episode_once(
                episode_qpos,
                episode_qvel,
                episode_action,
                episode_images,
            )
            saver.close()
            if not args.no_return_home:
                return_home(
                    realman,
                    home_joint,
                    seconds=args.return_home_seconds,
                    rate_hz=args.return_home_hz,
                    gripper_open=args.gripper_open,
                )
                returned_home = True
    finally:
        stop_event.set()
        if not returned_home and not args.no_return_home:
            return_home(
                realman,
                home_joint,
                seconds=args.return_home_seconds,
                rate_hz=args.return_home_hz,
                gripper_open=args.gripper_open,
            )
        realman.end()
        teleoperator.shm.close()
        teleoperator.shm.unlink()

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
