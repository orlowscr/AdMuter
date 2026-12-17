"""Compare detector decisions with hand labels.

Label files are CSV with a header row `t,label`, one row per change:

    t,label
    0,show
    612.5,ad
    790.0,show

Each row means "from t seconds on, it's this". Times are seconds into the
recording.
"""

from __future__ import annotations

import bisect
import csv
from dataclasses import dataclass, field
from pathlib import Path

SHOW, AD = "show", "ad"


def load_labels(path: str | Path) -> list[tuple[float, str]]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip().lower()
            if label not in (SHOW, AD):
                raise ValueError(f"Unknown label {label!r} in {path}")
            rows.append((float(row["t"]), label))
    rows.sort()
    return rows


def save_labels(path: str | Path, labels: list[tuple[float, str]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "label"])
        for t, label in sorted(labels):
            w.writerow([f"{t:.2f}", label])


def label_at(labels: list[tuple[float, str]], t: float) -> str:
    i = bisect.bisect_right([x[0] for x in labels], t) - 1
    return labels[i][1] if i >= 0 else SHOW


def ad_breaks(labels: list[tuple[float, str]], end_t: float) -> list[tuple[float, float]]:
    breaks = []
    for i, (t, label) in enumerate(labels):
        if label == AD:
            stop = labels[i + 1][0] if i + 1 < len(labels) else end_t
            breaks.append((t, stop))
    return breaks


@dataclass
class Report:
    seconds: float = 0.0
    accuracy: float = 0.0
    muted_during_show_s: float = 0.0
    unmuted_during_ad_s: float = 0.0
    breaks: int = 0
    breaks_detected: int = 0
    mute_delays_s: list[float] = field(default_factory=list)
    unmute_delays_s: list[float] = field(default_factory=list)
    false_mutes: list[float] = field(default_factory=list)

    def summary(self) -> str:
        def stats(xs):
            if not xs:
                return "n/a"
            xs = sorted(xs)
            return f"median {xs[len(xs) // 2]:.1f}s, worst {xs[-1]:.1f}s"

        lines = [
            f"Analysed {self.seconds / 60:.1f} min, accuracy {self.accuracy * 100:.1f}%",
            f"Ad breaks caught: {self.breaks_detected}/{self.breaks}",
            f"Delay to mute after ad starts: {stats(self.mute_delays_s)}",
            f"Delay to unmute after show returns: {stats(self.unmute_delays_s)}",
            f"Muted during the show: {self.muted_during_show_s:.1f}s total, "
            f"{len(self.false_mutes)} false mute(s)"
            + (f" at {', '.join(f'{t:.0f}s' for t in self.false_mutes)}" if self.false_mutes else ""),
            f"Not muted during ads: {self.unmuted_during_ad_s:.1f}s total",
        ]
        return "\n".join(lines)


def evaluate(decisions: list[tuple[float, str]], labels: list[tuple[float, str]]) -> Report:
    """decisions: (t, state) per processed frame. 'unknown' counts as not muted."""
    r = Report()
    if len(decisions) < 2:
        return r
    end_t = decisions[-1][0]
    r.seconds = end_t - decisions[0][0]
    correct = 0.0
    prev_muted = False
    for (t, state), (t_next, _) in zip(decisions, decisions[1:] + [(end_t, None)]):
        dt = max(t_next - t, 0.0)
        muted = state == AD
        truth = label_at(labels, t)
        if muted == (truth == AD):
            correct += dt
        elif muted:
            r.muted_during_show_s += dt
        else:
            r.unmuted_during_ad_s += dt
        if muted and not prev_muted and truth != AD:
            # Muting while the show is on (not a late unmute: that's a
            # continuation, since prev_muted would be True).
            r.false_mutes.append(t)
        prev_muted = muted
    r.accuracy = correct / r.seconds if r.seconds else 0.0

    times = [d[0] for d in decisions]
    for start, stop in ad_breaks(labels, end_t):
        if start >= end_t:
            continue
        r.breaks += 1
        i = bisect.bisect_left(times, start)
        mute_t = next((t for t, s in decisions[i:] if t >= start and s == AD), None)
        if mute_t is not None and mute_t < stop:
            r.breaks_detected += 1
            r.mute_delays_s.append(mute_t - start)
            if stop < end_t:
                j = bisect.bisect_left(times, stop)
                unmute_t = next((t for t, s in decisions[j:] if s != AD), None)
                if unmute_t is not None:
                    r.unmute_delays_s.append(unmute_t - stop)
    return r
