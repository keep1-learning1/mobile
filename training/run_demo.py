"""Run smolvla policy on RealMan robot using the lightweight arm controller.

Unlike ``real/run_smolvla_realman_demo.py``, this script does NOT import
``real.realman_interface`` and therefore avoids the pinocchio/casadi
dependency chain entirely.

Pipeline:
1) PICK phase: policy closes gripper (grip < threshold for N steps)
2) PLACE phase: policy opens gripper (grip > threshold for N steps)
3) HOME phase: smoothly interpolate back to the recorded start posture

Usage:
    cd /home/mzy/code/realman_television
    source .venv_smolvla312/bin/activate
    python training/run_demo.py \
        --policy-path training/checkpoints/smolvla_ft_wrap2/checkpoints/030000/pretrained_model \
        --dataset-root training/lerobot_dataset/realman_collected_wrap_clean
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.policies import make_policy, make_pre_post_processors

from training.arm_controller import LightweightArmController


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_host_port(value: Optional[str]) -> Optional[tuple[str, int]]:
    if not value:
        return None
    host, port = value.rsplit(":", 1)
    return host, int(port)


def load_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def angular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest signed angular difference for diagnostics."""
    return (np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi


def wrap_to_pi(values: np.ndarray) -> np.ndarray:
    return ((np.asarray(values) + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def canonicalize_joint_state(joints: np.ndarray) -> np.ndarray:
    """Return a copy of the joint array. Joint angles are kept as-is
    (no wrapping) because the training data uses unwrapped continuous
    angles to avoid artificial 360° discontinuities."""
    return np.asarray(joints, dtype=np.float32).copy()


def load_dataset_start_poses(dataset_root: str) -> list[tuple[int, np.ndarray]]:
    """Load the first qpos of each recorded episode for start-pose checks."""
    try:
        import pyarrow.parquet as pq
    except Exception as exc:
        print(f"[Demo][warn] Could not import pyarrow for start-pose check: {exc}")
        return []

    data_root = Path(dataset_root) / "data"
    files = sorted(data_root.glob("chunk-*/*.parquet"))
    starts: dict[int, tuple[int, np.ndarray]] = {}
    for fp in files:
        try:
            table = pq.read_table(fp, columns=["episode_index", "frame_index", "observation.state"])
        except Exception as exc:
            print(f"[Demo][warn] Could not read {fp}: {exc}")
            continue

        episodes = np.asarray(table["episode_index"])
        frames = np.asarray(table["frame_index"])
        states = table["observation.state"].to_pylist()
        for i, episode in enumerate(episodes.tolist()):
            frame_index = int(frames[i])
            current = starts.get(int(episode))
            if current is None or frame_index < current[0]:
                starts[int(episode)] = (frame_index, canonicalize_joint_state(np.asarray(states[i], dtype=np.float32)[:7]))

    return [(episode, pose) for episode, (_frame, pose) in sorted(starts.items())]


def report_nearest_start_poses(current_joint: np.ndarray, start_poses: list[tuple[int, np.ndarray]], *, top_k: int = 3) -> float | None:
    if not start_poses:
        return None

    rows: list[tuple[float, float, int, np.ndarray, np.ndarray]] = []
    for episode, pose in start_poses:
        diff_deg = np.rad2deg(np.abs(angular_diff(pose, current_joint)))
        rows.append((float(np.mean(diff_deg)), float(np.max(diff_deg)), episode, pose, diff_deg))

    rows.sort(key=lambda row: (row[0], row[1]))
    print("[Demo] Nearest recorded start poses:")
    for mean_deg, max_deg, episode, pose, diff_deg in rows[:top_k]:
        print(
            f"  episode {episode:02d}: mean_diff={mean_deg:.1f} deg, "
            f"max_diff={max_deg:.1f} deg, "
            f"pose_deg={np.round(np.rad2deg(pose), 1).tolist()}, "
            f"diff_deg={np.round(diff_deg, 1).tolist()}"
        )

    return rows[0][1]


def to_numpy_action(action_out: Any) -> np.ndarray:
    if isinstance(action_out, torch.Tensor):
        arr = action_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(action_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0, 0]   # (B, chunk_size, action_dim) -> (action_dim,)
    elif arr.ndim == 2:
        arr = arr[0]       # (B, action_dim) -> (action_dim,)
    return arr.astype(np.float32)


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
        result = np.clip(result, -6.28, 6.28)  # wider range for unwrapped joints
    return result


def interpolate_to_home(
    arm: LightweightArmController,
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
        arm.send_joint_command(j)
        arm.send_hand_command(gripper_open)
        time.sleep(1.0 / rate_hz)


def _shortest_angular_target(start: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a copy of target adjusted so each joint takes the shortest angular path from start."""
    diff = target - start
    # Wrap diff to [-pi, pi] to find the shortest path for each joint
    wrapped_diff = (diff + np.pi) % (2.0 * np.pi) - np.pi
    return start + wrapped_diff


def _move_to_seed_pose(
    arm: LightweightArmController,
    start_joint: np.ndarray,
    target_joint: np.ndarray,
    target_gripper: float,
    *,
    rate_hz: float = 10.0,
    max_delta: float = 0.05,
) -> None:
    """Smooth linear interpolation from start_joint to target_joint along the shortest angular path.

    Each step wraps relative to the previous command (instead of [-π, π]),
    ensuring continuity across the ±π boundary and keeping all commands within
    a small delta from the previous one.
    """
    target_adj = _shortest_angular_target(start_joint, target_joint)
    dist = np.max(np.abs(target_adj - start_joint))
    steps = max(120, int(dist / max_delta * 4))
    arm.send_hand_command(target_gripper)
    prev_cmd = start_joint.copy()
    for i in range(steps):
        alpha = float(i + 1) / float(steps)
        j_raw = (1.0 - alpha) * start_joint + alpha * target_adj
        # Wrap each joint relative to the previous command to keep path continuous
        diff = j_raw - prev_cmd
        diff_wrapped = (diff + np.pi) % (2.0 * np.pi) - np.pi
        j_cmd = prev_cmd + diff_wrapped
        arm.send_joint_command(j_cmd)
        prev_cmd = j_cmd
        time.sleep(1.0 / rate_hz)
    # Ensure final position
    final_diff = target_joint - prev_cmd
    final_wrapped = prev_cmd + (final_diff + np.pi) % (2.0 * np.pi) - np.pi
    arm.send_joint_command(final_wrapped)
    arm.send_hand_command(target_gripper)
    time.sleep(0.5)


def _cleanup_demo(arm: LightweightArmController, shm: shared_memory.SharedMemory) -> None:
    try:
        arm.shutdown()
    finally:
        shm.close()
        shm.unlink()


def _cleanup_embedded_image_server(
    server: Any | None,
    thread: threading.Thread | None = None,
) -> None:
    if server is None:
        return
    stop = getattr(server, "stop", None)
    if callable(stop):
        try:
            stop()
        except Exception as exc:
            print(f"[Demo][warn] Failed to stop embedded image server: {exc}")
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)


def _start_embedded_image_server(
    *,
    camera_type: str,
    camera_id: str,
    image_shape: tuple[int, int],
    fps: int,
    port: int,
) -> tuple[Any, threading.Thread]:
    """Start the repo's ZMQ image server in this process.

    This keeps the policy demo as a one-command path while still feeding the
    same shared-memory image client used by the normal two-process setup.
    """
    # Loading through the teleop package imports Vuer, which is not needed for
    # camera streaming and may be absent from the SmolVLA virtualenv.
    server_path = REPO_ROOT / "teleop" / "image_server" / "image_server_copy.py"
    spec = importlib.util.spec_from_file_location("embedded_image_server_copy", server_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load image server from {server_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ImageServer = module.ImageServer

    if camera_type == "opencv":
        parsed_camera_id: int | str = int(camera_id) if str(camera_id).isdigit() else camera_id
    else:
        parsed_camera_id = str(camera_id)

    config = {
        "fps": int(fps),
        "head_camera_type": camera_type,
        "head_camera_image_shape": [int(image_shape[0]), int(image_shape[1])],
        "head_camera_id_numbers": [parsed_camera_id],
    }
    server = ImageServer(config, port=int(port), Unit_Test=False)
    thread = threading.Thread(target=server.send_process, name="embedded-image-server", daemon=True)
    thread.start()
    return server, thread


# ---------------------------------------------------------------------------
# Main demo loop
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run smolvla on RealMan (pick -> place -> home)")
    parser.add_argument("--config", default="real/config.yml", help="RealMan connection config")
    parser.add_argument(
        "--policy-path",
        default="training/checkpoints/smolvla_ft_wrap2/checkpoints/030000/pretrained_model",
        help="Path to pretrained_model directory (contains config.json / model.safetensors)",
    )
    parser.add_argument("--dataset-root", default="training/lerobot_dataset/realman_collected_wrap_clean")
    parser.add_argument("--dataset-repo-id", default="local/realman_collected_wrap_clean")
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
    parser.add_argument("--max-joint-delta-rad", type=float, default=0.015)
    parser.add_argument("--max-home-deviation-rad", type=float, default=2.0)
    parser.add_argument(
        "--move-to-seed",
        action="store_true",
        help="Optionally move to a recorded dataset seed pose before inference.",
    )
    parser.add_argument(
        "--move-to-start-episode",
        type=int,
        default=None,
        help="Optionally move to the recorded start pose of this dataset episode before inference.",
    )
    parser.add_argument(
        "--move-to-nearest-start",
        action="store_true",
        help="Automatically move to the nearest training start pose before inference.",
    )
    parser.add_argument(
        "--max-seed-move-deg",
        type=float,
        default=35.0,
        help="Refuse --move-to-seed if any joint would move more than this many degrees.",
    )
    parser.add_argument(
        "--max-start-diff-deg",
        type=float,
        default=45.0,
        help="Warn when the nearest recorded start pose differs by more than this.",
    )
    parser.add_argument(
        "--strict-start-pose",
        action="store_true",
        help="Exit instead of running when current joints are far from all recorded starts.",
    )
    parser.add_argument("--disable-gripper", action="store_true")
    parser.add_argument("--gripper-open", type=float, default=1.0)
    parser.add_argument("--gripper-close", type=float, default=0.0)
    parser.add_argument(
        "--max-gripper-delta",
        type=float,
        default=0.03,
        help="Maximum normalized gripper change per control step.",
    )
    parser.add_argument("--use-zero-qvel", dest="use_zero_qvel", action="store_true", default=True,
                        help="Use zero qvel to match training data distribution.")
    parser.add_argument("--use-live-qvel", dest="use_zero_qvel", action="store_false",
                        help="Use real-time finite-difference qvel.")
    parser.add_argument("--min-image-std", type=float, default=3.0)
    parser.add_argument(
        "--image-wait-timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for a non-blank camera frame before sending policy commands.",
    )
    parser.add_argument(
        "--max-stale-frames",
        type=int,
        default=10,
        help="Stop after this many consecutive stale/blank frames during policy control.",
    )
    parser.add_argument("--debug-every", type=int, default=20)
    parser.add_argument("--head-stream-address", type=str, default=None,
                        help="IP address of the head camera image server (ZMQ). "
                             "Defaults to value from config YAML (streams.head) or 127.0.0.1.")
    parser.add_argument("--image-server-port", type=int, default=None,
                        help="Port of the head camera image server (ZMQ). "
                             "Defaults to value from config YAML or 5555.")
    parser.add_argument("--head-stream-topic", type=str, default="head",
                        help="ZMQ topic for head camera stream")
    parser.add_argument(
        "--start-image-server",
        action="store_true",
        help="Start a local camera image server in this process before policy control.",
    )
    parser.add_argument(
        "--camera-type",
        choices=("realsense", "opencv"),
        default="realsense",
        help="Camera backend used with --start-image-server.",
    )
    parser.add_argument(
        "--camera-id",
        default="346122070621",
        help="RealSense serial or OpenCV device id used with --start-image-server.",
    )
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--left-arm-ip", type=str, default="192.168.1.20",
                        help="IP of left arm controller")
    parser.add_argument("--left-arm-port", type=int, default=8080,
                        help="Port of left arm controller")
    args = parser.parse_args(argv)

    # ----- Load arm connection config -----
    settings = load_config(args.config) if Path(args.config).exists() else {}
    hand_cfg = settings.get("hand", {})

    # ----- Resolve image stream address from config or CLI args -----
    streams_cfg = settings.get("streams", {})
    head_stream_raw = streams_cfg.get("head", "127.0.0.1:5555")

    # Parse address from config: support "host:port", "host:port#topic", or "host:port"
    cfg_address = head_stream_raw
    cfg_topic = None
    if isinstance(head_stream_raw, dict):
        cfg_address = head_stream_raw.get("address", "127.0.0.1:5555")
        cfg_topic = head_stream_raw.get("topic", None)
    elif isinstance(head_stream_raw, str):
        if "#" in head_stream_raw:
            cfg_address, cfg_topic = head_stream_raw.split("#", 1)
        else:
            cfg_address = head_stream_raw
            cfg_topic = None

    # Determine image server host and port
    if args.head_stream_address is None:
        if ":" in cfg_address:
            image_host, image_port_str = cfg_address.rsplit(":", 1)
            image_port = int(image_port_str)
        else:
            image_host = cfg_address
            image_port = args.image_server_port if args.image_server_port else 5555
    else:
        image_host = args.head_stream_address
        image_port = args.image_server_port if args.image_server_port else 5555

    # Determine topic: CLI arg > config > default "head"
    image_topic = args.head_stream_topic
    if image_topic == "head" and cfg_topic is not None:
        image_topic = cfg_topic

    print(f"[Demo] Image stream: {image_host}:{image_port} topic={image_topic}")

    # ----- Shared memory for image -----
    img_shape = (480, 640, 3)
    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(img_shape) * np.uint8().itemsize))
    np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).fill(0)
    embedded_image_server = None
    embedded_image_thread = None

    if args.start_image_server:
        if image_host not in {"127.0.0.1", "localhost", "0.0.0.0"}:
            print(
                "[Demo][warn] --start-image-server publishes locally, but "
                f"--head-stream-address resolves to {image_host!r}. "
                "Using 127.0.0.1 for the embedded server/client path."
            )
            image_host = "127.0.0.1"
        try:
            embedded_image_server, embedded_image_thread = _start_embedded_image_server(
                camera_type=args.camera_type,
                camera_id=args.camera_id,
                image_shape=img_shape[:2],
                fps=args.camera_fps,
                port=image_port,
            )
            time.sleep(1.0)
            print(
                "[Demo] Embedded image server started: "
                f"{args.camera_type} camera={args.camera_id} port={image_port}"
            )
        except Exception as exc:
            print(f"[Demo][err] Failed to start embedded image server: {exc}")
            _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
            shm.close()
            shm.unlink()
            return 1

    # ----- Init arm controller (no IK, no pinocchio) -----
    arm = LightweightArmController(
        arm_ip=args.left_arm_ip,
        arm_port=args.left_arm_port,
        enable_hand=hand_cfg.get("enable", True) and not args.disable_gripper,
        hand_scale=hand_cfg.get("scale", 1000),
        img_shape=img_shape,
        shm=shm,
        image_server_address=image_host,
        image_server_port=image_port,
        image_server_topic=image_topic,
    )

    # ----- Load policy -----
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
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
        dataset_stats=ds_meta.stats,
    )
    policy.eval()
    policy.reset()

    # ----- Read current joint state -----
    home_joint = None
    for _ in range(50):
        home_joint = arm.get_current_joints()
        if home_joint is not None:
            break
        time.sleep(0.1)
    if home_joint is None:
        print("[Demo] ERROR: Failed to read robot joint state. Exiting.")
        _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
        _cleanup_demo(arm, shm)
        return 1
    home_joint = canonicalize_joint_state(home_joint)
    print(f"[Demo] Current joints: {np.round(np.rad2deg(home_joint), 1)} deg")

    dataset_start_poses = load_dataset_start_poses(args.dataset_root)
    nearest_start_max_diff = report_nearest_start_poses(home_joint, dataset_start_poses)

    # ----- Find nearest training start pose -----
    start_pose_map = {episode: pose for episode, pose in dataset_start_poses}
    nearest_start_episode: int | None = None
    nearest_start_pose: np.ndarray | None = None
    if dataset_start_poses:
        rows = []
        for ep, pose in dataset_start_poses:
            diff_deg = np.rad2deg(np.abs(angular_diff(pose, home_joint)))
            rows.append((float(np.max(diff_deg)), ep, pose))
        rows.sort(key=lambda r: r[0])
        nearest_start_episode = rows[0][1]
        nearest_start_pose = rows[0][2]

    if nearest_start_max_diff is not None and nearest_start_max_diff > args.max_start_diff_deg:
        msg = (
            "[Demo][warn] Current arm pose is far from the closest training start "
            f"(episode {nearest_start_episode}, max joint diff {nearest_start_max_diff:.1f} deg > {args.max_start_diff_deg:.1f} deg). "
            "For SmolVLA absolute joint actions, the arm MUST start near a training pose.\n"
            "[Demo][hint] Run with --move-to-nearest-start to automatically move to the nearest training start, "
            "or manually place the arm near one of the poses listed above, then re-run."
        )
        print(msg)
        if args.strict_start_pose:
            _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
            _cleanup_demo(arm, shm)
            return 1

    # ----- Optional recorded start pose -----
    # Moving to a recorded start from an arbitrary physical pose can create a
    # large, surprising motion.  Keep this opt-in and bounded.
    SEED_JOINT_DEG = np.array([16.9, 9.6, -5.2, 104.8, -7.1, 29.7, -122.3], dtype=np.float32)
    SEED_JOINT_RAD = np.deg2rad(SEED_JOINT_DEG)
    SEED_GRIPPER = 0.9  # open gripper

    target_start_pose = None
    target_start_label = None
    if args.move_to_start_episode is not None:
        target_start_pose = start_pose_map.get(args.move_to_start_episode)
        target_start_label = f"episode {args.move_to_start_episode:02d}"
        if target_start_pose is None:
            print(f"[Demo][err] No recorded start pose found for {target_start_label}.")
            _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
            _cleanup_demo(arm, shm)
            return 1
    elif args.move_to_nearest_start and nearest_start_pose is not None:
        target_start_pose = nearest_start_pose
        target_start_label = f"episode {nearest_start_episode:02d} (nearest)"
    elif args.move_to_seed:
        target_start_pose = SEED_JOINT_RAD
        target_start_label = "episode 00 seed"

    if target_start_pose is not None:
        seed_delta_deg = np.rad2deg(angular_diff(target_start_pose, home_joint))
        max_seed_delta = float(np.max(np.abs(seed_delta_deg)))
        print(
            f"[Demo] Requested move to recorded start pose ({target_start_label}). "
            f"max_joint_delta={max_seed_delta:.1f} deg"
        )
        if max_seed_delta > args.max_seed_move_deg:
            print(
                "[Demo][err] Refusing recorded-start move because it is too large: "
                f"{max_seed_delta:.1f} deg > {args.max_seed_move_deg:.1f} deg.\n"
                f"[Demo][hint] Manually move the arm near {target_start_label} pose:\n"
                f"         {np.round(np.rad2deg(target_start_pose), 1)} deg\n"
                "         Then re-run with --move-to-start-episode <ep> for fine adjustment."
            )
            _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
            _cleanup_demo(arm, shm)
            return 1
        try:
            print(
                f"[Demo] Moving arm to {target_start_label}: "
                f"{np.round(np.rad2deg(target_start_pose), 1)} deg ..."
            )
            _move_to_seed_pose(arm, home_joint, target_start_pose, SEED_GRIPPER, rate_hz=args.rate_hz)
        except KeyboardInterrupt:
            print("[Demo] Interrupted during recorded-start move. Cleaning up.")
            _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
            _cleanup_demo(arm, shm)
            return 130
        print("[Demo] Recorded start pose reached. Starting policy inference.")

        current_joints = arm.get_current_joints()
        if current_joints is not None:
            current_joints = canonicalize_joint_state(current_joints)
            print(f"[Demo] Verified joints after start move: {np.round(np.rad2deg(current_joints), 1)} deg")
        else:
            current_joints = np.asarray(target_start_pose, dtype=np.float32).copy()
        home_joint = current_joints
    else:
        print("[Demo] Skipping automatic seed move; using current joints as home.")

    # ----- Load per-joint action limits from model stats -----
    joint_min = None
    joint_max = None
    try:
        import safetensors
        stats_path = Path(args.policy_path) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        if stats_path.exists():
            tensors = safetensors.safe_open(str(stats_path), "pt")
            act_min = tensors.get_tensor("action.min").numpy()
            act_max = tensors.get_tensor("action.max").numpy()
            joint_min = act_min[:7].astype(np.float32)
            joint_max = act_max[:7].astype(np.float32)
            # Add small buffer
            joint_min = joint_min - 0.1
            joint_max = joint_max + 0.1
            # If the physical start pose is just outside the recorded stats,
            # keep it legal so the first policy step cannot jump to a stats
            # boundary before normal delta limiting takes effect.
            joint_min = np.minimum(joint_min, home_joint - 0.05)
            joint_max = np.maximum(joint_max, home_joint + 0.05)
            print(f"[Demo] Loaded joint limits from model stats:")
            for i in range(7):
                print(f"  Joint {i}: [{joint_min[i]:+.2f}, {joint_max[i]:+.2f}]")
    except Exception as e:
        print(f"[Demo][warn] Could not load per-joint limits from stats: {e}")

    # ----- Runtime state -----
    prev_joint_cmd = home_joint.copy()
    last_gripper = float(args.gripper_open)
    prev_state = np.concatenate([home_joint, np.array([last_gripper], dtype=np.float32)])
    prev_time = time.time()

    phase = "pick"
    phase_start = time.time()
    close_count = 0
    open_count = 0
    step_idx = 0

    stop_event = threading.Event()

    def key_listener():
        while not stop_event.is_set():
            cmd = input().strip().lower()
            if cmd in {"q", "quit", "stop"}:
                print("[Demo] Stop requested.")
                stop_event.set()
                return

    threading.Thread(target=key_listener, daemon=True).start()

    print("[Demo] Running. Type 'q' + Enter to stop.")
    print(f"[Demo] Task: {args.task}")
    print("[Demo] Phase = PICK")

    rate = max(1.0, args.rate_hz)
    stale_frame_count = 0

    # ------------------------------------------------------------------
    # Do not start policy control until the image client has delivered a
    # real frame.  A black shared-memory buffer can make the policy emit a
    # strong biased joint target, which looks like an untargeted swing.
    # ------------------------------------------------------------------
    print("[Demo] Waiting for valid camera frames...")
    img_wait_start = time.time()
    try:
        while not stop_event.is_set() and (time.time() - img_wait_start) < args.image_wait_timeout:
            frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
            frame_std = float(frame.std())
            frame_min = int(frame.min())
            frame_max = int(frame.max())
            elapsed = time.time() - img_wait_start

            if args.debug_every > 0:
                print(
                    f"[Demo][img-wait] {elapsed:.1f}s: "
                    f"min={frame_min}, max={frame_max}, std={frame_std:.1f}"
                )

            if frame_std > args.min_image_std and frame_max > 10:
                print(f"[Demo] Image stream ready. (std={frame_std:.1f}, max={frame_max})")
                break

            time.sleep(0.5)
        else:
            if not stop_event.is_set():
                hint = (
                    "Start the image server in another terminal:\n"
                    "  source .venv_smolvla312/bin/activate\n"
                    "  cd /home/mzy/code/realman_television\n"
                    "  python teleop/image_server/image_server_copy.py\n"
                    "or run this demo with --start-image-server."
                )
                print(
                    "[Demo][err] Timed out waiting for camera frames. "
                    "SmolVLA needs the head camera image stream before it can act.\n"
                    f"[Demo][hint] {hint}"
                )
                stop_event.set()
                _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
                _cleanup_demo(arm, shm)
                return 1
    except KeyboardInterrupt:
        print("[Demo] Interrupted while waiting for camera frames. Cleaning up.")
        stop_event.set()
        _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
        _cleanup_demo(arm, shm)
        return 130

    try:
        while not stop_event.is_set():
            now = time.time()
            if now - phase_start > args.max_seconds and phase != "home":
                print("[Demo] Max duration reached. Switching to HOME.")
                phase = "home"

            # ----- Camera frame from shared memory -----
            frame = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf).copy()
            if frame.ndim != 3 or frame.shape[-1] != 3:
                time.sleep(1.0 / rate)
                continue
            frame_std = float(frame.std())
            if frame_std < args.min_image_std:
                stale_frame_count += 1
                if stale_frame_count > args.max_stale_frames:
                    print(
                        "[Demo][err] Camera stream appears stale/blank "
                        f"({stale_frame_count} consecutive frames, std={frame_std:.1f}). "
                        "Stopping before sending more policy commands."
                    )
                    break
                if args.debug_every > 0 and (step_idx % args.debug_every == 0):
                    print(
                        f"[Demo][warn] Skipping stale frame "
                        f"(std={frame_std:.1f} < {args.min_image_std}), "
                        f"count={stale_frame_count}"
                    )
                time.sleep(0.05)
                continue
            stale_frame_count = 0

            # ----- Current joint state -----
            joints = arm.get_current_joints()
            if joints is None:
                joints = prev_joint_cmd.copy()
            else:
                joints = canonicalize_joint_state(joints)

            # ----- Build observation -----
            dt = max(1e-3, now - prev_time)
            qpos = np.concatenate([joints, np.array([last_gripper], dtype=np.float32)])
            if args.use_zero_qvel:
                qvel = np.zeros_like(qpos, dtype=np.float32)
            else:
                qvel = (qpos - prev_state) / dt
            obs_state = np.concatenate([qpos, qvel], axis=0).astype(np.float32)

            task_text = args.task
            img_chw = np.transpose(frame, (2, 0, 1)).astype(np.float32) / 255.0

            obs = {
                "observation.state": torch.from_numpy(obs_state).unsqueeze(0),
                "observation.images.head": torch.from_numpy(img_chw).unsqueeze(0),
                "task": [task_text],
            }

            # ----- Policy inference -----
            with torch.no_grad():
                proc = preprocessor(obs)
                action = policy.select_action(proc)
                action = postprocessor(action)
            action = to_numpy_action(action)

            if action.size < 8:
                raise RuntimeError(f"Action dim={action.size}, expected >= 8")

            raw_joint = action[:7].astype(np.float32)
            raw_gripper = float(np.clip(action[7], 0.0, 1.0))

            joint_cmd = clamp_action(
                prev_joint_cmd, raw_joint, args.max_joint_delta_rad,
                joint_min=joint_min, joint_max=joint_max,
            )
            grip_delta = np.clip(raw_gripper - last_gripper, -args.max_gripper_delta, args.max_gripper_delta)
            grip_cmd = float(np.clip(last_gripper + grip_delta, 0.0, 1.0))

            joint_cmd = np.clip(
                joint_cmd,
                home_joint - args.max_home_deviation_rad,
                home_joint + args.max_home_deviation_rad,
            )

            # ----- Send to arm -----
            arm.send_joint_command(joint_cmd)
            arm.send_hand_command(grip_cmd)

            # ----- Debug -----
            step_idx += 1
            if args.debug_every > 0 and (step_idx % args.debug_every == 0):
                print(
                    f"[Demo][dbg] phase={phase} step={step_idx} "
                    f"grip={grip_cmd:.3f} "
                    f"raw_dmax={float(np.max(np.abs(raw_joint - prev_joint_cmd))):.4f} "
                    f"cmd_dmax={float(np.max(np.abs(joint_cmd - prev_joint_cmd))):.4f}"
                )
                print(
                    f"[Demo][dbg] joints_deg current={np.round(np.rad2deg(joints), 1).tolist()} "
                    f"raw={np.round(np.rad2deg(raw_joint), 1).tolist()} "
                    f"cmd={np.round(np.rad2deg(joint_cmd), 1).tolist()}"
                )

            # ----- Phase transition -----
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
                current = arm.get_current_joints()
                if current is None:
                    current = prev_joint_cmd.copy()
                else:
                    current = canonicalize_joint_state(current)
                interpolate_to_home(
                    arm, current, home_joint,
                    seconds=args.home_seconds, rate_hz=rate,
                    gripper_open=args.gripper_open,
                )
                print("[Demo] Done: returned to home posture.")
                break

            prev_joint_cmd = joint_cmd
            last_gripper = grip_cmd
            prev_state = qpos
            prev_time = now
            time.sleep(max(0.0, 1.0 / rate))

    except KeyboardInterrupt:
        print("[Demo] Interrupted.")
    finally:
        stop_event.set()
        _cleanup_embedded_image_server(embedded_image_server, embedded_image_thread)
        _cleanup_demo(arm, shm)
        print("[Demo] Cleanup complete.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
