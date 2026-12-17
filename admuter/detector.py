"""Turn per-frame logo and black-frame readings into a steady show/ad decision."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config
from .features import LogoTracker, is_black
from .screen import ScreenRectifier

SHOW, AD, UNKNOWN = "show", "ad", "unknown"


@dataclass
class Decision:
    t: float
    state: str
    score: float | None
    black: bool
    corner: int | None
    changed: bool
    reason: str


class AdDetector:
    def __init__(self, config: Config):
        self.config = config
        cfg = config.detector
        self.cfg = cfg
        self.rectify = ScreenRectifier(config.tv_corners, cfg.work_width, cfg.work_height)
        self.logo = LogoTracker(cfg, config.logo_box)
        self.state = UNKNOWN
        self._absent_since: float | None = None
        self._present_since: float | None = None
        self._last_black: float = -1e9
        self.last_work_frame: np.ndarray | None = None

    def process(self, t: float, frame_bgr: np.ndarray) -> Decision:
        work = self.rectify(frame_bgr)
        self.last_work_frame = work
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        return self.process_gray(t, gray)

    def process_gray(self, t: float, gray: np.ndarray) -> Decision:
        cfg = self.cfg
        black = is_black(gray, cfg)
        if black:
            self._last_black = t
        reading = self.logo.update(t, gray, self.state)
        score = reading.score
        prev = self.state
        reason = ""

        if reading.adopted:
            # Just (re)learned a logo, so it's on screen now.
            self.state = SHOW
            self._absent_since = None
            self._present_since = t
            reason = "learned logo"
        elif score is None:
            self.state = UNKNOWN
            reason = "no logo learned yet"
        else:
            if score >= cfg.present_threshold:
                self._absent_since = None
                if self._present_since is None:
                    self._present_since = t
            elif score <= cfg.absent_threshold:
                self._present_since = None
                if self._absent_since is None:
                    self._absent_since = t
            # In the dead band, keep both timers as they are.

            if self.state != AD and self._absent_since is not None:
                quick = self._last_black >= self._absent_since - cfg.black_lookback_s
                need = cfg.ad_confirm_after_black_s if quick else cfg.ad_confirm_s
                if t - self._absent_since >= need:
                    self.state = AD
                    reason = "logo gone" + (" after black frame" if quick else "")
            elif self.state != SHOW and self._present_since is not None:
                if t - self._present_since >= cfg.show_confirm_s:
                    self.state = SHOW
                    reason = "logo back"

        return Decision(t, self.state, score, black, reading.corner, self.state != prev, reason)
