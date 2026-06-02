"""List locally connected RealSense and OpenCV cameras.

Run inside the same virtual environment used by the demo:
    python training/list_cameras.py
"""

from __future__ import annotations

from pathlib import Path


def list_realsense() -> None:
    print("RealSense devices:")
    try:
        import pyrealsense2 as rs
    except Exception as exc:
        print(f"  pyrealsense2 unavailable: {exc}")
        return

    try:
        ctx = rs.context()
        devices = list(ctx.query_devices())
    except Exception as exc:
        print(f"  failed to query RealSense devices: {exc}")
        return

    if not devices:
        print("  none found")
        return

    for idx, dev in enumerate(devices):
        def info(kind: object) -> str:
            try:
                return dev.get_info(kind)
            except Exception:
                return "unknown"

        name = info(rs.camera_info.name)
        serial = info(rs.camera_info.serial_number)
        product_line = info(rs.camera_info.product_line)
        print(f"  [{idx}] name={name} serial={serial} product_line={product_line}")


def list_opencv(max_index: int = 10) -> None:
    print("OpenCV /dev/video devices:")
    try:
        import cv2
    except Exception as exc:
        print(f"  cv2 unavailable: {exc}")
        return

    candidates = sorted(Path("/dev").glob("video*"))
    if candidates:
        print("  device nodes:", " ".join(str(p) for p in candidates))
    else:
        print("  no /dev/video* nodes found")

    found = False
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        ok = bool(cap.isOpened())
        if ok:
            ret, frame = cap.read()
            if ret and frame is not None:
                found = True
                height, width = frame.shape[:2]
                print(f"  [{index}] opened, first_frame={width}x{height}")
            else:
                print(f"  [{index}] opened, but no frame")
        cap.release()

    if not found:
        print("  no readable OpenCV camera found in indices 0-9")


def main() -> None:
    list_realsense()
    print()
    list_opencv()


if __name__ == "__main__":
    main()
