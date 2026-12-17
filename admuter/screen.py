"""Cut the TV picture out of the camera image and flatten it to a rectangle.

With four corners, this undoes the viewing angle (a perspective warp). A
camera mounted on top of the TV uses a wide lens that also bends the
screen's straight edges into curves; clicking the middle of each edge as
well lets us follow those curves (a Coons patch through the 8 points).
"""

from __future__ import annotations

import cv2
import numpy as np


def _edge(a, m, b, u):
    """Quadratic curve through a (u=0), m (u=0.5) and b (u=1)."""
    u = u[..., None]
    return (1 - u) * (1 - 2 * u) * a + 4 * u * (1 - u) * m + u * (2 * u - 1) * b


def coons_maps(corners, midpoints, width: int, height: int):
    """Maps for cv2.remap. corners: TL, TR, BR, BL. midpoints: top, right,
    bottom, left edge midpoints, all in camera pixels."""
    tl, tr, br, bl = (np.asarray(p, np.float64) for p in corners)
    mt, mr, mb, ml = (np.asarray(p, np.float64) for p in midpoints)
    u = np.linspace(0, 1, width)[None, :].repeat(height, 0)
    v = np.linspace(0, 1, height)[:, None].repeat(width, 1)
    top, bottom = _edge(tl, mt, tr, u), _edge(bl, mb, br, u)
    left, right = _edge(tl, ml, bl, v), _edge(tr, mr, br, v)
    U, V = u[..., None], v[..., None]
    bilinear = (1 - U) * (1 - V) * tl + U * (1 - V) * tr + (1 - U) * V * bl + U * V * br
    pts = (1 - V) * top + V * bottom + (1 - U) * left + U * right - bilinear
    return pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32)


class ScreenRectifier:
    def __init__(self, corners, width: int, height: int, midpoints=None):
        """corners: TL, TR, BR, BL in camera pixels, or None for the full frame.
        midpoints: optional top, right, bottom, left edge midpoints for wide lenses."""
        self.width = width
        self.height = height
        self._matrix = None
        self._maps = None
        if corners is not None and midpoints is not None:
            self._maps = coons_maps(corners, midpoints, width, height)
        elif corners is not None:
            src = np.asarray(corners, np.float32)
            dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            self._matrix = cv2.getPerspectiveTransform(src, dst)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self._maps is not None:
            return cv2.remap(frame, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        if self._matrix is None:
            return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return cv2.warpPerspective(
            frame, self._matrix, (self.width, self.height), flags=cv2.INTER_LINEAR
        )
