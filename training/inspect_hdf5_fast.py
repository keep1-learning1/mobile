"""Fast inspection for collected_data HDF5 episodes."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def summarize_one(path: Path) -> dict[str, float | int | str]:
    with h5py.File(path, "r") as f:
        obs = f.get("observations")
        if obs is None:
            return {"file": path.name, "status": "missing observations"}
        if "action" not in f:
            return {"file": path.name, "status": "missing action"}

        qpos = obs.get("qpos")
        qvel = obs.get("qvel")
        img = obs.get("images", {}).get("head") if "images" in obs else None
        action = f["action"]

        t = int(action.shape[0])
        act_std = float(np.std(action[:])) if t > 0 else 0.0
        qpos_std = float(np.std(qpos[:])) if qpos is not None and qpos.shape[0] > 0 else 0.0
        img_std = float(np.std(img[:])) if img is not None and img.shape[0] > 0 else -1.0
        return {
            "file": path.name,
            "status": "ok",
            "steps": t,
            "action_dim": int(action.shape[1]) if action.ndim == 2 else -1,
            "qpos_dim": int(qpos.shape[1]) if qpos is not None and qpos.ndim == 2 else -1,
            "act_std": act_std,
            "qpos_std": qpos_std,
            "img_std": img_std,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Quickly inspect collected_data HDF5 quality.")
    parser.add_argument("--data", default="collected_data")
    parser.add_argument("--max", type=int, default=10)
    args = parser.parse_args()

    data_dir = Path(args.data)
    files = sorted([p for p in data_dir.iterdir() if p.suffix in {".h5", ".hdf5", ".hdf"}])
    if not files:
        print(f"No HDF5 files found in: {data_dir}")
        return 1

    files = files[: max(1, args.max)]
    print(f"[inspect] total files in dir={len(list(data_dir.glob('*.hdf5')))}, showing={len(files)}")
    good = 0
    total_steps = 0
    for p in files:
        try:
            s = summarize_one(p)
            if s["status"] == "ok":
                good += 1
                total_steps += int(s["steps"])
                print(
                    f"{s['file']}: T={s['steps']}, act_dim={s['action_dim']}, qpos_dim={s['qpos_dim']}, "
                    f"act_std={s['act_std']:.5f}, qpos_std={s['qpos_std']:.5f}, img_std={s['img_std']:.2f}"
                )
            else:
                print(f"{s['file']}: {s['status']}")
        except Exception as exc:
            print(f"{p.name}: error -> {exc}")

    print(f"[summary] valid={good}/{len(files)}, total_steps={total_steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
