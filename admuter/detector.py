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
        self.rectify = ScreenRectifier(
            config.tv_corners, cfg.work_width, cfg.work_height, config.tv_edge_midpoints
        )
        self.logo = LogoTracker(cfg, config.logo_box)
        self.state = UNKNOWN
        self._absent_since: float | None = None
        self._present_since: float | None = None
        self._last_black: float = -1e9
        self._ad_since: float | None = None
        self.rhythm = BlackRhythm(cfg)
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
        self.rhythm.update(t, black)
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
            if cfg.fallback_black_rhythm and self.rhythm.in_break(t):
                if self.state != AD:
                    self.state = AD
                    reason = "no logo: black frames on the ad rhythm"
            elif self.state == AD:
                self.state = SHOW
                reason = "no logo: ad rhythm ended"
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

        # Safety net: never stay muted for longer than any real ad break.
        if self.state == AD:
            if self._ad_since is None or prev != AD:
                self._ad_since = t
            if score is not None and t - self._ad_since >= cfg.max_break_s:
                self.logo.forget()
                self.rhythm.reset()
                self.state = SHOW
                self._absent_since = self._present_since = None
                reason = "logo gone too long: assuming this program has none"
        else:
            self._ad_since = None

        return Decision(t, self.state, score, black, reading.corner, self.state != prev, reason)


class BlackRhythm:
    """Spots ad breaks from black frames alone. Ads come in 15-second
    multiples with a brief black frame between them; two or more black
    frames spaced on that rhythm mean we're in a break."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._events: list[float] = []  # start time of each black run
        self._in_black = False
        self._last_on_rhythm: float | None = None

    def _on_rhythm(self, gap: float) -> bool:
        slot = self.cfg.rhythm_slot_s
        n = round(gap / slot)
        return n >= 1 and gap <= self.cfg.rhythm_max_gap_s and abs(gap - n * slot) <= self.cfg.rhythm_tolerance_s

    def update(self, t: float, black: bool) -> None:
        if black and not self._in_black:
            if self._events and self._on_rhythm(t - self._events[-1]):
                self._last_on_rhythm = t
            self._events = (self._events + [t])[-8:]
        self._in_black = black

    def in_break(self, t: float) -> bool:
        return self._last_on_rhythm is not None and t - self._last_on_rhythm < self.cfg.rhythm_show_after_s
