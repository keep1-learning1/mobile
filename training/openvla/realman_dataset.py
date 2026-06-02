"""
Custom PyTorch Dataset for OpenVLA fine-tuning on RealMan HDF5 episodes.

Two action modes:
  "absolute"     image[t] -> action[t+1] (absolute 7-joint + gripper)
  "delta_joint"  image[t] -> delta[t] where:
                   delta[:7] = action[t+h, :7] - qpos[t, :7]     (arm delta)
                   delta[7]  = action[t+h, 7]                     (gripper absolute)
  "command_delta" image[t] -> delta[t] where:
                   delta[:7] = action[t+h, :7] - action[t, :7]   (command delta)
                   delta[7]  = action[t+h, 7]                     (gripper absolute)

Delta mode is recommended: OpenVLA has no proprioception input, so asking it
to predict absolute joint angles from vision alone causes mode collapse.
Predicting "which direction + how much to move" is a much easier learning
target that aligns with OpenVLA's pretraining distribution.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.vla.action_tokenizer import ActionTokenizer

IGNORE_INDEX = -100


class RealManDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        action_tokenizer: ActionTokenizer,
        base_tokenizer: PreTrainedTokenizerBase,
        image_transform,
        task: str = "pick up turtle toy and place into paper box, then return home",
        stats_path: str | None = None,
        action_mode: str = "delta_joint",
        action_horizon: int = 1,
    ) -> None:
        self.action_tokenizer = action_tokenizer
        self.base_tokenizer = base_tokenizer
        self.image_transform = image_transform
        self.task = task
        self.action_mode = action_mode
        self.action_horizon = max(1, int(action_horizon))

        data_dir = Path(data_dir)
        hdf5_files = sorted(data_dir.glob("*.hdf5"))
        if not hdf5_files:
            hdf5_files = sorted(data_dir.glob("*.h5"))
        if not hdf5_files:
            raise FileNotFoundError(f"No HDF5 files found in {data_dir}")

        _SKIP = {"episode_20260325-190717", "episode_20260416-215159"}
        self.samples: List[Dict[str, Any]] = []
        self._file_handles: Dict[str, h5py.File] = {}
        all_targets = []

        for fp in hdf5_files:
            if fp.stem in _SKIP:
                continue
            try:
                f = h5py.File(fp, "r")
                self._file_handles[str(fp)] = f
                action = np.asarray(f["action"][:], dtype=np.float32)
                qpos = np.asarray(f["observations"]["qpos"][:], dtype=np.float32)
                T = action.shape[0]
                if T <= self.action_horizon or qpos.shape[0] < T:
                    f.close()
                    del self._file_handles[str(fp)]
                    continue

                for t in range(T - self.action_horizon):
                    target_t = t + self.action_horizon
                    if action_mode == "delta_joint":
                        target = np.empty(8, dtype=np.float32)
                        target[:7] = action[target_t, :7] - qpos[t, :7]
                        target[7] = action[target_t, 7]
                    elif action_mode == "command_delta":
                        target = np.empty(8, dtype=np.float32)
                        target[:7] = action[target_t, :7] - action[t, :7]
                        target[7] = action[target_t, 7]
                    else:
                        target = action[target_t].copy()
                    self.samples.append({
                        "file": str(fp),
                        "frame": t,
                        "target": target,
                    })
                all_targets.append(np.stack([s["target"] for s in self.samples[- (T - self.action_horizon):]], axis=0))
            except Exception:
                continue

        if not self.samples:
            raise RuntimeError("No valid frames found (need episodes with >=2 frames)")

        # Compute or load action statistics
        if stats_path is not None and Path(stats_path).exists():
            with open(stats_path) as f:
                stats = json.load(f)
            saved_action_mode = stats.get("action_mode")
            if saved_action_mode is not None and saved_action_mode != action_mode:
                raise ValueError(
                    f"Stats at {stats_path} were generated for action_mode={saved_action_mode!r}, "
                    f"but requested action_mode={action_mode!r}."
                )
            saved_action_horizon = stats.get("action_horizon")
            if saved_action_horizon is not None and int(saved_action_horizon) != self.action_horizon:
                raise ValueError(
                    f"Stats at {stats_path} were generated for action_horizon={saved_action_horizon!r}, "
                    f"but requested action_horizon={self.action_horizon!r}."
                )
            self.q01 = np.array(stats["q01"], dtype=np.float32)
            self.q99 = np.array(stats["q99"], dtype=np.float32)
        else:
            all_tgt = np.concatenate(all_targets, axis=0)
            self.q01 = np.percentile(all_tgt, 1, axis=0).astype(np.float32)
            self.q99 = np.percentile(all_tgt, 99, axis=0).astype(np.float32)
            if stats_path is not None:
                Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
                with open(stats_path, "w") as f:
                    json.dump(
                        {
                            "action_mode": action_mode,
                            "action_horizon": self.action_horizon,
                            "q01": self.q01.tolist(),
                            "q99": self.q99.tolist(),
                        },
                        f,
                    )

        act_dim = all_targets[0].shape[1]
        self._dataset_name = "realman"
        self.dataset_statistics = {
            self._dataset_name: {
                "action": {
                    "q01": self.q01,
                    "q99": self.q99,
                }
            }
        }

        print(
            f"[RealManDataset] mode={action_mode}, horizon={self.action_horizon}, "
            f"{len(self.samples)} frames from {len(hdf5_files)} episodes"
        )
        print(f"[RealManDataset] Action dim: {act_dim}")
        print(f"[RealManDataset] q01: {np.round(self.q01, 3)}")
        print(f"[RealManDataset] q99: {np.round(self.q99, 3)}")

    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        q_range = self.q99 - self.q01
        q_range = np.where(q_range < 1e-8, 1.0, q_range)
        normed = (action - self.q01) / q_range * 2.0 - 1.0
        return np.clip(normed, -1.0, 1.0).astype(np.float32)

    def _denormalize_action(self, normed: np.ndarray) -> np.ndarray:
        q_range = self.q99 - self.q01
        q_range = np.where(q_range < 1e-8, 1.0, q_range)
        return (normed + 1.0) / 2.0 * q_range + self.q01

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        f = self._file_handles[sample["file"]]
        t = sample["frame"]
        img_bgr = np.asarray(f["observations"]["images"]["head"][t], dtype=np.uint8)
        target = sample["target"].copy()

        img_rgb = img_bgr[..., ::-1].copy()
        img_pil = Image.fromarray(img_rgb)

        norm_action = self._normalize_action(target)

        prompt_builder = PurePromptBuilder("openvla")
        prompt_builder.add_turn("human", f"What action should the robot take to {self.task}?")
        prompt_builder.add_turn("gpt", self.action_tokenizer(norm_action))
        prompt_text = prompt_builder.get_prompt()

        input_ids = self.base_tokenizer(prompt_text, add_special_tokens=True).input_ids
        labels = list(input_ids)

        input_ids = torch.tensor(input_ids)
        labels = torch.tensor(labels)
        pixel_values = self.image_transform(img_pil)

        n_action_tokens = int(norm_action.shape[0])
        labels[:-(n_action_tokens + 1)] = IGNORE_INDEX

        return dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            labels=labels,
        )
