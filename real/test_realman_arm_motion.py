"""Tiny RealMan arm command smoke test.

This script reads the current left-arm joints, sends a very small offset, then
returns to the original pose. Use it to determine whether the arm SDK command
path is actually moving the robot, independent of VR/IK.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from real.Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test RealMan arm joint commands.")
    parser.add_argument("--host", default="192.168.1.20")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--joint", type=int, default=0, help="0-based joint index to nudge.")
    parser.add_argument("--delta-deg", type=float, default=3.0)
    parser.add_argument("--speed", type=int, default=20)
    parser.add_argument("--mode", choices=("movej", "canfd", "follow"), default="movej")
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--send-seconds", type=float, default=1.0)
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--canfd-follow", action="store_true")
    args = parser.parse_args()

    arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
    ret = arm.rm_create_robot_arm(args.host, args.port)
    print(f"[test] connect ret={ret} host={args.host}:{args.port}")

    state_ret, state = arm.rm_get_current_arm_state()
    print(f"[test] state_ret={state_ret}")
    if state_ret != 0:
        return 1

    current = np.asarray(state.get("joint"), dtype=float)
    if current.shape[0] < 7:
        print(f"[test][err] invalid joint state: {current}")
        return 1

    target = current.copy()
    target[int(args.joint)] += float(args.delta_deg)
    print(f"[test] current deg={np.round(current, 3).tolist()}")
    print(f"[test] target  deg={np.round(target, 3).tolist()} mode={args.mode}")

    if args.mode == "movej":
        move_ret = arm.rm_movej(target.tolist(), int(args.speed), 0, 0, 1)
    elif args.mode == "follow":
        rets = []
        end_time = time.time() + float(args.send_seconds)
        interval = 1.0 / max(float(args.rate_hz), 1e-6)
        while time.time() < end_time:
            rets.append(arm.rm_movej_follow(target.tolist()))
            time.sleep(interval)
        move_ret = 0 if rets and all(ret == 0 for ret in rets) else (rets[-1] if rets else -999)
        print(f"[test] follow sent={len(rets)} ok={sum(ret == 0 for ret in rets)}")
    else:
        rets = []
        end_time = time.time() + float(args.send_seconds)
        interval = 1.0 / max(float(args.rate_hz), 1e-6)
        while time.time() < end_time:
            rets.append(arm.rm_movej_canfd(target.tolist(), bool(args.canfd_follow), 0, 0, 0))
            time.sleep(interval)
        move_ret = 0 if rets and all(ret == 0 for ret in rets) else (rets[-1] if rets else -999)
        print(
            f"[test] canfd sent={len(rets)} ok={sum(ret == 0 for ret in rets)} "
            f"follow={args.canfd_follow}"
        )
    print(f"[test] move ret={move_ret}")

    time.sleep(float(args.hold_seconds))
    state_ret, state = arm.rm_get_current_arm_state()
    after = np.asarray(state.get("joint"), dtype=float) if state_ret == 0 else None
    print(f"[test] after deg={np.round(after, 3).tolist() if after is not None else None}")

    print("[test] returning to original pose...")
    back_ret = arm.rm_movej(current.tolist(), int(args.speed), 0, 0, 1)
    print(f"[test] return ret={back_ret}")
    return 0 if move_ret == 0 and back_ret == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
