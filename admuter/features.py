"""Frame features: is the network logo on screen, and is the frame black.

Logo detection works without knowing the channel. TV networks keep a small
logo ("bug") fixed in a corner during programs and almost always remove it
during commercials. In the camera image, the logo is a set of edges that stay
in the same place while everything around them moves. We keep a running
average of edges in each corner ("persistence"); pixels that are edges in
nearly every frame form the logo mask. To check if the logo is there right
now, we compare how often the mask pixels are edges in the last second
against how often nearby non-logo pixels are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectorConfig

_KERNEL = np.ones((3, 3), np.uint8)


def is_black(gray: np.ndarray, cfg: DetectorConfig) -> bool:
    mean, std = cv2.meanStdDev(gray)
    return float(mean[0][0]) < cfg.black_mean and float(std[0][0]) < cfg.black_std


def edge_map(gray: np.ndarray) -> np.ndarray:
    """Binary edge map as float32 0/1, dilated by one pixel so small camera
    jitter doesn't break the logo outline."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.dilate(edges, _KERNEL)
    return (edges > 0).astype(np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _ema_alpha(dt: float, tau: float) -> float:
    return 1.0 - math.exp(-max(dt, 1e-3) / tau)


@dataclass
class LogoReading:
    score: float | None  # 0 = logo absent, 1 = logo fully present, None = no logo learned
    corner: int | None
    mask_pixels: int
    adopted: bool  # a logo template was (re)learned on this frame


class LogoTracker:
    """Learns where the logo is and scores whether it's on screen now."""

    def __init__(self, cfg: DetectorConfig, logo_box: list[int] | None = None):
        self.cfg = cfg
        w, h = cfg.work_width, cfg.work_height
        cw, ch = int(w * cfg.corner_width), int(h * cfg.corner_height)
        if logo_box:
            x, y, bw, bh = logo_box
            self.rois = [(x, y, bw, bh)]
        else:
            # top-left, top-right, bottom-right, bottom-left
            self.rois = [(0, 0, cw, ch), (w - cw, 0, cw, ch), (w - cw, h - ch, cw, ch), (0, h - ch, cw, ch)]
            if cfg.search_edges:
                bw, bh = int(w * cfg.edge_band_width), int(h * cfg.edge_band_height)
                bx = (w - bw) // 2
                self.rois += [(bx, 0, bw, bh), (bx, h - bh, bw, bh)]  # top, bottom
        self.persist = [np.zeros((r[3], r[2]), np.float32) for r in self.rois]
        self.recent = [np.zeros((r[3], r[2]), np.float32) for r in self.rois]
        self.template: np.ndarray | None = None
        self.template_corner: int | None = None
        self._last_t: float | None = None
        self._t0: float | None = None
        self._candidate: tuple[int, np.ndarray] | None = None
        self._candidate_since: float | None = None
        self._last_refresh = -1e9

    # -- learning -----------------------------------------------------------
    def forget(self) -> None:
        """Drop the learned logo (it seems to be gone for good)."""
        self.template = None
        self.template_corner = None
        self._candidate = None
        self._candidate_since = None
        for p in self.persist:
            p[:] = 0

    @staticmethod
    def _remove_long_lines(mask: np.ndarray) -> np.ndarray:
        """Remove straight lines that run across most of the region: the edge
        of letterbox or pillarbox bars, or a bezel. They stay put through ads
        too, so they'd look like a logo that never leaves."""
        h, w = mask.shape
        m = mask.astype(np.uint8)
        horiz = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, max(3, int(w * 0.8))), np.uint8))
        vert = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, int(h * 0.8)), 1), np.uint8))
        lines = cv2.dilate(horiz | vert, _KERNEL, iterations=2)
        return (m & ~lines.astype(bool)).astype(bool)

    def _candidate_mask(self, i: int) -> np.ndarray | None:
        mask = self._remove_long_lines(self.persist[i] > self.cfg.mask_threshold)
        frac = mask.mean()
        if self.cfg.min_mask_fraction <= frac <= self.cfg.max_mask_fraction:
            return mask
        return None

    def _best_candidate(self) -> tuple[int, np.ndarray] | None:
        best = None
        for i in range(len(self.rois)):
            m = self._candidate_mask(i)
            if m is not None and (best is None or m.sum() > best[1].sum()):
                best = (i, m)
        return best

    def _adopt(self, corner: int, mask: np.ndarray) -> None:
        self.template_corner = corner
        self.template = mask.copy()
        self._candidate = None
        self._candidate_since = None

    def _consider_new(self, t: float, current: np.ndarray | None) -> bool:
        """Adopt a static mark different from the current logo once it has
        held still for adopt_new_logo_s. Returns True if adopted."""
        cand = self._best_candidate()
        is_new = cand is not None and (
            current is None or cand[0] != self.template_corner or _iou(cand[1], current) < 0.3
        )
        if not is_new:
            self._candidate = None
            self._candidate_since = None
            return False
        same = (
            self._candidate is not None
            and self._candidate[0] == cand[0]
            and _iou(self._candidate[1], cand[1]) > 0.5
        )
        if not same:
            self._candidate_since = t
        self._candidate = cand
        if t - self._candidate_since >= self.cfg.adopt_new_logo_s:
            self._adopt(*cand)
            return True
        return False

    # -- scoring ------------------------------------------------------------
    def _score(self) -> float:
        i, mask = self.template_corner, self.template
        recent = self.recent[i]
        near = cv2.dilate(mask.astype(np.uint8), _KERNEL, iterations=4).astype(bool)
        background = ~near
        bg = float(recent[background].mean()) if background.any() else 0.0
        on_logo = float(recent[mask].mean())
        return float(np.clip((on_logo - bg) / max(1.0 - bg, 1e-3), 0.0, 1.0))

    def update(self, t: float, gray: np.ndarray, state: str) -> LogoReading:
        """gray: rectified grayscale frame. state: the detector's current
        decision ("show", "ad" or "unknown"), used to decide when to learn."""
        cfg = self.cfg
        dt = 0.1 if self._last_t is None else t - self._last_t
        self._last_t = t
        if self._t0 is None:
            self._t0 = t
        a_long = _ema_alpha(dt, cfg.persistence_tau_s)
        a_short = _ema_alpha(dt, cfg.recent_tau_s)

        black = is_black(gray, cfg)
        for i, (x, y, w, h) in enumerate(self.rois):
            e = edge_map(gray[y : y + h, x : x + w])
            self.recent[i] += a_short * (e - self.recent[i])
            # Don't let black frames wipe out what we've learned.
            if not black:
                self.persist[i] += a_long * (e - self.persist[i])

        adopted = False
        warm = t - self._t0 >= cfg.warmup_s

        startup = t - self._t0 < cfg.warmup_s + 10.0
        if self.template is None and startup:
            # Right after start, a static mark in a corner is almost surely
            # the logo: take it at once.
            if warm:
                cand = self._best_candidate()
                if cand is not None:
                    self._adopt(*cand)
                    adopted = True
        elif self.template is None:
            # Later on, a new mark has to stay put for a while first, so
            # static text in an ad isn't mistaken for a logo.
            adopted = self._consider_new(t, None)
        else:
            # Follow small camera shifts while we're confident it's the show.
            if state == "show" and t - self._last_refresh > 5.0:
                self._last_refresh = t
                m = self._candidate_mask(self.template_corner)
                if m is not None and _iou(m, self.template) > 0.5:
                    self.template = m
            # A different logo that has stayed put for a while means a
            # channel change (or we learned the wrong thing at startup).
            if state != "show":
                adopted = self._consider_new(t, self.template)

        if self.template is None:
            return LogoReading(None, None, 0, adopted)
        return LogoReading(self._score(), self.template_corner, int(self.template.sum()), adopted)
