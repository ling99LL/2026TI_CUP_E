#!/usr/bin/env python3
"""Read-only deployment and camera diagnostic."""

import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import yaml


def main():
    result = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": {"version": np.__version__, "path": np.__file__},
        "opencv": {"version": cv2.__version__, "path": cv2.__file__},
        "python_path": sys.path,
        "video0": os.path.exists("/dev/video0"),
        "camera": {},
    }
    capture = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_FPS, 30)
    ok_count = 0
    frame = None
    started = time.monotonic()
    for _ in range(20):
        ok, candidate = capture.read()
        if ok:
            ok_count += 1
            frame = candidate
    elapsed = time.monotonic() - started
    result["camera"] = {
        "opened": capture.isOpened(),
        "frames": ok_count,
        "fps": round(ok_count / max(elapsed, 0.001), 1),
        "shape": list(frame.shape) if frame is not None else None,
    }
    capture.release()
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config.yaml",
    )
    with open(config_path, "r", encoding="utf-8") as handle:
        result["config_sections"] = sorted((yaml.safe_load(handle) or {}).keys())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

