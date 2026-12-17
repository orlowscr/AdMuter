"""Synthetic 'TV seen through a webcam' video, for tests and demos.

Programs have a semi-transparent network logo in the bottom-right corner and
ads don't. Content is moving shapes with scene cuts, the TV is seen at an
angle with camera noise, flicker and small shakes.
"""

from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

SHOW, AD = "show", "ad"

DEFAULT_TIMELINE = [
    # (label, seconds, black frames before this segment[, logo shown during show])
    (SHOW, 60, False),
    (AD, 40, True),
    (SHOW, 60, True),
    (AD, 30, False),
    (SHOW, 50, True),
]

TV_CORNERS = [[170, 95], [800, 120], [790, 470], [180, 440]]
# A wide-lens camera on top of the TV, looking down at the screen: the top
# edge is close and wide, the bottom far and narrow, and the lens bends lines.
TOP_CORNERS = [[60, 40], [900, 40], [690, 470], [270, 470]]
BARREL_K = 0.35
CAM_SIZE = (960, 540)
W, H = 640, 360


class _Scene:
    def __init__(self, rng: np.random.Generator, busy: float):
        self.rng = rng
        c1, c2 = rng.integers(20, 235, 3), rng.integers(20, 235, 3)
        ramp = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
        self.bg = (c1 * (1 - ramp) + c2 * ramp).astype(np.float32).repeat(H, axis=0)
        n = int(rng.integers(4, 9) * busy)
        self.shapes = []
        for _ in range(max(n, 2)):
            self.shapes.append(
                dict(
                    pos=rng.uniform([0, 0], [W, H]),
                    vel=rng.uniform(-60, 60, 2) * busy,
                    size=rng.uniform(25, 90),
                    color=tuple(int(c) for c in rng.integers(0, 255, 3)),
                    kind=int(rng.integers(0, 2)),
                )
            )

    def render(self, dt: float) -> np.ndarray:
        img = self.bg.astype(np.uint8).copy()
        for s in self.shapes:
            s["pos"] = (s["pos"] + s["vel"] * dt) % [W, H]
            x, y = (int(v) for v in s["pos"])
            r = int(s["size"])
            if s["kind"]:
                cv2.circle(img, (x, y), r // 2, s["color"], -1)
            else:
                cv2.rectangle(img, (x - r // 2, y - r // 3), (x + r // 2, y + r // 3), s["color"], -1)
        return img


def _draw_logo(img: np.ndarray) -> None:
    overlay = img.copy()
    cv2.putText(overlay, "QTV", (548, 338), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(overlay, (540, 310), (620, 348), (255, 255, 255), 2)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, dst=img)


def _draw_ad_text(img: np.ndarray) -> None:
    cv2.putText(img, "CALL NOW", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


def _barrel_maps(k: float = BARREL_K):
    w, h = CAM_SIZE
    c = np.array([w / 2, h / 2])
    R = np.hypot(w / 2, h / 2)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xs - c[0], ys - c[1]
    f = 1 + k * (dx * dx + dy * dy) / (R * R)
    return (c[0] + dx * f).astype(np.float32), (c[1] + dy * f).astype(np.float32)


def _barrel_point(q, k: float = BARREL_K):
    """Where an undistorted point lands after the barrel distortion."""
    w, h = CAM_SIZE
    c = np.array([w / 2, h / 2])
    R = np.hypot(w / 2, h / 2)
    q = np.asarray(q, np.float64)
    p = q.copy()
    for _ in range(50):
        r2 = np.sum((p - c) ** 2) / (R * R)
        p = c + (q - c) / (1 + k * r2)
    return p


def top_view_calibration():
    """The 4 corners and 4 edge midpoints of the TV as the top camera sees
    them: what a user would click in `admuter calibrate`."""
    tl, tr, br, bl = (np.array(p, np.float64) for p in TOP_CORNERS)
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, np.float32(TOP_CORNERS))

    def proj(x, y):
        v = M @ np.array([x, y, 1.0])
        return _barrel_point(v[:2] / v[2])

    corners = [proj(0, 0), proj(W - 1, 0), proj(W - 1, H - 1), proj(0, H - 1)]
    mids = [proj(W / 2, 0), proj(W - 1, H / 2), proj(W / 2, H - 1), proj(0, H / 2)]
    return [p.tolist() for p in corners], [p.tolist() for p in mids]


def generate(
    timeline=DEFAULT_TIMELINE, fps: float = 10.0, seed: int = 1, view: str = "front"
) -> Iterator[tuple[float, np.ndarray, str]]:
    """Yield (t, camera_frame_bgr, true_label). view: "front" (TV seen at an
    angle) or "top" (wide-lens camera on top of the TV)."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    dst = np.float32(TOP_CORNERS if view == "top" else TV_CORNERS)
    barrel = _barrel_maps() if view == "top" else None
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    dt = 1.0 / fps
    t = 0.0
    for label, seconds, black_before, *rest in timeline:
        has_logo = rest[0] if rest else True
        scene, next_cut = None, 0.0
        seg_t = 0.0
        black_s = 0.5 if black_before else 0.0
        static_text_until = 0.0
        while seg_t < seconds:
            if seg_t < black_s:
                tv = np.full((H, W, 3), 8, np.uint8)
            else:
                if scene is None or seg_t >= next_cut:
                    busy = 1.6 if label == AD else 1.0
                    scene = _Scene(rng, busy)
                    next_cut = seg_t + rng.uniform(2.0, 4.0 if label == AD else 7.0)
                    if label == AD and rng.random() < 0.3:
                        static_text_until = seg_t + 5.0
                tv = scene.render(dt)
                if label == SHOW and has_logo:
                    _draw_logo(tv)
                elif seg_t < static_text_until:
                    _draw_ad_text(tv)
            # Camera view: TV at an angle in a dim room, with shake, flicker, noise.
            shake = np.float32([[1, 0, rng.normal(0, 0.6)], [0, 1, rng.normal(0, 0.6)]])
            cam = cv2.warpPerspective(tv, M, CAM_SIZE, borderValue=(30, 28, 25))
            if barrel is not None:
                cam = cv2.remap(cam, barrel[0], barrel[1], cv2.INTER_LINEAR, borderValue=(30, 28, 25))
            cam = cv2.warpAffine(cam, shake, CAM_SIZE, borderMode=cv2.BORDER_REPLICATE)
            gain = 1.0 + 0.05 * np.sin(t * 7.0)
            noise = np.empty(cam.shape, np.int16)
            cv2.randn(noise, 0, 4)
            cam = cv2.convertScaleAbs(cam, alpha=gain)
            cam = np.clip(cam.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            yield t, cam, label
            t += dt
            seg_t += dt


def write_video(path: str, labels_path: str | None = None, fps: float = 10.0, seed: int = 1) -> None:
    from .evaluate import save_labels

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, CAM_SIZE)
    labels, last = [], None
    for t, frame, label in generate(fps=fps, seed=seed):
        writer.write(frame)
        if label != last:
            labels.append((t, label))
            last = label
    writer.release()
    if labels_path:
        save_labels(labels_path, labels)
