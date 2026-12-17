"""Read frames from a webcam or a recorded video, with timestamps in seconds."""

from __future__ import annotations

import sys
import time
from typing import Iterator

import cv2
import numpy as np


def open_source(source: str, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    if source.isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source!r}")
    return cap


def is_live(source: str) -> bool:
    return source.isdigit()


def frames(
    source: str, max_fps: float = 10.0, start_s: float = 0.0
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_seconds, BGR frame). For files, t is the position in the video
    and frames are subsampled to max_fps. For cameras, t is wall-clock time
    since start and frames are throttled to max_fps."""
    cap = open_source(source)
    try:
        if is_live(source):
            t0 = time.monotonic()
            next_t = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = time.monotonic() - t0
                if t + 1e-6 < next_t:
                    continue
                next_t = t + 1.0 / max_fps
                yield t, frame
        else:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if start_s > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
            step = max(1, round(fps / max_fps))
            idx = int(start_s * fps)
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if idx % step == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    yield idx / fps, frame
                idx += 1
    finally:
        cap.release()
