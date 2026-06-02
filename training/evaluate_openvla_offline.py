"""Offline sanity check for RealMan OpenVLA checkpoints.

Runs the same prompt / processor / predict_action path as the real demo on
recorded HDF5 frames, then compares predictions with the training target.

Supports both "absolute" and "delta_joint" action modes to match training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENVLA_ROOT = REPO_ROOT / "training" / "openvla"
if str(OPENVLA_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENVLA_ROOT))

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

AutoConfig.register("openvla", OpenVLAConfig)
AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)


SKIP_EPISODES = {"episode_20260325-190717", "episode_20260416-215159"}


def get_openvla_prompt(instruction: str) -> str:
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def iter_samples(
    data_dir: Path, action_mode: str, action_horizon: int, max_episodes: int, stride: int
) -> Iterable[tuple[Path, int, np.ndarray, np.ndarray]]:
    episodes = [p for p in sorted(data_dir.glob("*.hdf5")) if p.stem not in SKIP_EPISODES]
    if max_episodes > 0:
        episodes = episodes[:max_episodes]

    for episode in episodes:
        with h5py.File(episode, "r") as f:
            images = f["observations"]["images"]["head"]
            actions = np.asarray(f["action"][:], dtype=np.float32)
            qpos = np.asarray(f["observations"]["qpos"][:], dtype=np.float32)
            for t in range(0, max(0, len(actions) - action_horizon), stride):
                target_t = t + action_horizon
                img_bgr = np.asarray(images[t], dtype=np.uint8)
                if action_mode == "delta_joint":
                    target = np.empty(8, dtype=np.float32)
                    target[:7] = actions[target_t, :7] - qpos[t, :7]
                    target[7] = actions[target_t, 7]
                elif action_mode == "command_delta":
                    target = np.empty(8, dtype=np.float32)
                    target[:7] = actions[target_t, :7] - actions[t, :7]
                    target[7] = actions[target_t, 7]
                else:
                    target = actions[target_t].copy()
                yield episode, t, img_bgr[..., ::-1].copy(), target


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RealMan OpenVLA on recorded frames")
    parser.add_argument("--model-path", default="training/checkpoints/openvla_realman_delta/merged")
    parser.add_argument("--data-dir", default="collected_data")
    parser.add_argument("--task", default="pick up turtle toy and place into paper box, then return home")
    parser.add_argument("--action-mode", default="delta_joint", choices=["absolute", "delta_joint", "command_delta"])
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=3)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; OpenVLA 7B offline eval needs a visible GPU.")

    device = torch.device(args.device)
    model_path = Path(args.model_path)
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
    vla = AutoModelForVision2Seq.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    ).to(device)

    stats_file = model_path / "dataset_statistics.json"
    with stats_file.open("r", encoding="utf-8") as handle:
        vla.norm_stats = json.load(handle)
    vla.eval()

    prompt = get_openvla_prompt(args.task)
    preds: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    rows: list[tuple[str, int, np.ndarray, np.ndarray]] = []

    with torch.no_grad():
        for episode, t, img_rgb, target in iter_samples(
            Path(args.data_dir), args.action_mode, max(1, args.action_horizon), args.max_episodes, args.stride
        ):
            inputs = processor(prompt, Image.fromarray(img_rgb).convert("RGB")).to(device, dtype=torch.bfloat16)
            pred = vla.predict_action(**inputs, unnorm_key="realman", do_sample=False)
            pred = np.asarray(pred, dtype=np.float32).reshape(-1)[: target.shape[0]]
            preds.append(pred)
            tgts.append(target)
            if len(rows) < 8:
                rows.append((episode.name, t, pred.copy(), target.copy()))

    pred_arr = np.stack(preds)
    tgt_arr = np.stack(tgts)

    # Evaluate arm delta L1 (joints 0-6) and gripper L1 (joint 7) separately
    arm_l1 = float(np.abs(pred_arr[:, :7] - tgt_arr[:, :7]).mean())
    grip_l1 = float(np.abs(pred_arr[:, 7] - tgt_arr[:, 7]).mean())
    all_l1 = float(np.abs(pred_arr - tgt_arr).mean())

    print(f"samples={len(pred_arr)} model={model_path} mode={args.action_mode} horizon={args.action_horizon}")
    print(f"mean_l1_all={all_l1:.6f}  mean_l1_arm={arm_l1:.6f}  mean_l1_gripper={grip_l1:.6f}")
    print(f"per_dim_l1: {np.round(np.abs(pred_arr - tgt_arr).mean(axis=0), 5).tolist()}")
    print(f"pred_std:   {np.round(pred_arr.std(axis=0), 5).tolist()}")
    print(f"target_std: {np.round(tgt_arr.std(axis=0), 5).tolist()}")

    for episode, t, pred, target in rows:
        print(f"{episode} t={t} pred={np.round(pred, 4).tolist()} target={np.round(target, 4).tolist()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
