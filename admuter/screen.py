"""Cut the TV picture out of the camera image and flatten it to a rectangle."""

from __future__ import annotations

import cv2
import numpy as np


class ScreenRectifier:
    def __init__(self, corners, width: int, height: int):
        """corners: TL, TR, BR, BL in camera pixels, or None for the full frame."""
        self.width = width
        self.height = height
        self._corners = None if corners is None else np.asarray(corners, np.float32)
        self._matrix = None
        if self._corners is not None:
            dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            self._matrix = cv2.getPerspectiveTransform(self._corners, dst)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self._matrix is None:
            return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return cv2.warpPerspective(
            frame, self._matrix, (self.width, self.height), flags=cv2.INTER_LINEAR
        )
