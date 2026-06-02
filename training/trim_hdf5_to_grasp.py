"""Trim full pick-place HDF5 demos into approach+grasp-only demos.

The script keeps frames from the beginning of each episode until shortly after
the first gripper close. If the gripper later re-opens, that release/place part
is removed. Original files are never modified.

Example:
  python3 training/trim_hdf5_to_grasp.py \
    --input collected_data \
    --output collected_data_grasp_only
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np


def first_close_index(gripper: np.ndarray, threshold: float, min_hold: int) -> int | None:
    closed = np.asarray(gripper) <= threshold
    if min_hold <= 1:
        idx = np.flatnonzero(closed)
        return int(idx[0]) if len(idx) else None

    count = 0
    for i, value in enumerate(closed):
        count = count + 1 if bool(value) else 0
        if count >= min_hold:
            return i - min_hold + 1
    return None


def first_reopen_index(
    gripper: np.ndarray,
    start: int,
    threshold: float,
    min_hold: int,
) -> int | None:
    begin = min(len(gripper), start + 1)
    opened = np.asarray(gripper[begin:]) >= threshold
    count = 0
    for offset, value in enumerate(opened):
        count = count + 1 if bool(value) else 0
        if count >= min_hold:
            return begin + offset - min_hold + 1
    return None


def copy_attrs(src: h5py.AttributeManager, dst: h5py.AttributeManager) -> None:
    for key, value in src.items():
        dst[key] = value


def copy_trimmed_node(src: h5py.Group | h5py.Dataset, dst_parent: h5py.Group, name: str, keep: int) -> None:
    if isinstance(src, h5py.Group):
        dst_group = dst_parent.create_group(name)
        copy_attrs(src.attrs, dst_group.attrs)
        for child_name, child in src.items():
            copy_trimmed_node(child, dst_group, child_name, keep)
        return

    data = src[()]
    if isinstance(data, np.ndarray) and data.ndim >= 1 and data.shape[0] >= keep:
        data = data[:keep]

    kwargs = {}
    if isinstance(data, np.ndarray) and data.ndim > 0:
        if src.compression is not None:
            kwargs["compression"] = src.compression
        if src.compression_opts is not None:
            kwargs["compression_opts"] = src.compression_opts
        if src.chunks is not None:
            chunks = list(src.chunks)
            chunks[0] = min(chunks[0], data.shape[0])
            kwargs["chunks"] = tuple(chunks)
        kwargs["maxshape"] = (None, *data.shape[1:])

    dst = dst_parent.create_dataset(name, data=data, dtype=src.dtype, **kwargs)
    copy_attrs(src.attrs, dst.attrs)


def trim_one(
    src_path: Path,
    dst_path: Path,
    *,
    close_threshold: float,
    open_threshold: float,
    min_close_hold: int,
    min_open_hold: int,
    post_close_frames: int,
    min_keep_frames: int,
) -> tuple[bool, str]:
    with h5py.File(src_path, "r") as src:
        if "action" not in src:
            return False, "missing action"
        action = np.asarray(src["action"][:], dtype=np.float32)
        if action.ndim != 2 or action.shape[1] < 8:
            return False, f"bad action shape {action.shape}"
        gripper = action[:, 7]

        close_idx = first_close_index(gripper, close_threshold, min_close_hold)
        if close_idx is None:
            return False, "no close event"

        reopen_idx = first_reopen_index(
            gripper,
            close_idx,
            open_threshold,
            min_open_hold,
        )

        keep = close_idx + post_close_frames
        if reopen_idx is not None:
            keep = min(keep, reopen_idx)
        keep = int(np.clip(keep, min_keep_frames, len(gripper)))
        if reopen_idx is not None and keep <= close_idx:
            return False, f"release too soon after close close={close_idx} reopen={reopen_idx}"
        if keep <= close_idx:
            keep = min(len(gripper), close_idx + max(1, post_close_frames))
        if keep < min_keep_frames:
            return False, f"too short after trim keep={keep}"

        with h5py.File(dst_path, "w") as dst:
            copy_attrs(src.attrs, dst.attrs)
            dst.attrs["trimmed_from"] = src_path.name
            dst.attrs["trim_close_idx"] = close_idx
            dst.attrs["trim_reopen_idx"] = -1 if reopen_idx is None else reopen_idx
            dst.attrs["trim_keep_frames"] = keep
            dst.attrs["trim_mode"] = "approach_grasp_only"
            for name, node in src.items():
                copy_trimmed_node(node, dst, name, keep)

    reason = f"keep={keep} close={close_idx} reopen={-1 if reopen_idx is None else reopen_idx}"
    return True, reason


def main() -> int:
    parser = argparse.ArgumentParser(description="Trim full demos into approach+grasp-only HDF5 demos.")
    parser.add_argument("--input", default="collected_data")
    parser.add_argument("--output", default="collected_data_grasp_only")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--close-threshold", type=float, default=0.35)
    parser.add_argument("--open-threshold", type=float, default=0.75)
    parser.add_argument("--min-close-hold", type=int, default=3)
    parser.add_argument("--min-open-hold", type=int, default=5)
    parser.add_argument(
        "--post-close-frames",
        type=int,
        default=45,
        help="Keep this many frames after first close if no earlier release is detected.",
    )
    parser.add_argument("--min-keep-frames", type=int, default=40)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)
    if output_dir.exists():
        if args.overwrite:
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(f"{output_dir} exists. Use --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in input_dir.iterdir() if p.suffix in {".hdf5", ".h5", ".hdf"})
    kept = 0
    skipped = 0
    for src_path in files:
        dst_path = output_dir / src_path.name
        ok, reason = trim_one(
            src_path,
            dst_path,
            close_threshold=args.close_threshold,
            open_threshold=args.open_threshold,
            min_close_hold=args.min_close_hold,
            min_open_hold=args.min_open_hold,
            post_close_frames=args.post_close_frames,
            min_keep_frames=args.min_keep_frames,
        )
        if ok:
            kept += 1
            print(f"[keep] {src_path.name}: {reason}")
        else:
            skipped += 1
            if dst_path.exists():
                dst_path.unlink()
            print(f"[skip] {src_path.name}: {reason}")

    print(f"[summary] kept={kept}, skipped={skipped}, output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
