"""Configuration: where the TV is in the camera image, and detector tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class DetectorConfig:
    # Size the TV picture is warped to before analysis (16:9).
    work_width: int = 640
    work_height: int = 360

    # Fraction of the picture, per corner, searched for the network logo.
    corner_width: float = 0.25
    corner_height: float = 0.25

    # Edge persistence time constant (seconds). Static edges (the logo) build
    # up; moving content averages out.
    persistence_tau_s: float = 6.0
    # Short-term edge average (seconds) used to check if the logo is there now.
    recent_tau_s: float = 1.0
    # Persistence above this marks a pixel as part of the logo.
    mask_threshold: float = 0.65
    # Minimum / maximum logo size, as a fraction of the corner area.
    min_mask_fraction: float = 0.004
    max_mask_fraction: float = 0.30

    # Logo score (0 = absent, 1 = fully present) thresholds, with a dead band.
    present_threshold: float = 0.45
    absent_threshold: float = 0.25

    # How long the logo must be gone before we call an ad, and back before
    # we call the show. A black frame just before makes the ad call faster.
    ad_confirm_s: float = 3.0
    ad_confirm_after_black_s: float = 1.5
    black_lookback_s: float = 5.0
    show_confirm_s: float = 2.0

    # Black frame: mean brightness and spread below these (0-255).
    black_mean: float = 25.0
    black_std: float = 12.0

    # Learning a new logo (channel change, or starting mid-ad): a new static
    # mark must be stable this long before it's adopted.
    adopt_new_logo_s: float = 20.0
    # Seconds of learning before the first decision.
    warmup_s: float = 8.0

    # Also look for overlays along the top and bottom edges (score bugs,
    # tickers, centered logos), not just the corners.
    search_edges: bool = True
    edge_band_width: float = 0.5
    edge_band_height: float = 0.18

    # Safety net: ad breaks are rarely over 5 minutes. If the logo has been
    # gone this long, assume the program just doesn't have one: forget it,
    # unmute, and fall back to the black-frame rhythm below.
    max_break_s: float = 330.0

    # Fallback when no logo or overlay is found: ads are 15, 30, 45 or 60
    # seconds long with a short black frame between them, so black frames
    # that land on that rhythm mean an ad break.
    fallback_black_rhythm: bool = True
    rhythm_slot_s: float = 15.0
    rhythm_tolerance_s: float = 1.5
    rhythm_max_gap_s: float = 62.0
    # With no black frame on the rhythm for this long, the show is back.
    rhythm_show_after_s: float = 35.0


@dataclass
class ControlsConfig:
    # How to mute the TV: "roku" (Wi-Fi, for testing), "ir" (IR blaster), or "none".
    tv_method: str = "none"
    roku_host: str | None = None  # IP of the Roku TV; found automatically if empty
    ir_device: str = "/dev/lirc0"  # IR transmitter on the Pi
    ir_code_file: str = "ir/mute.txt"  # recorded mute button, see `admuter ir-learn`

    # Spotify. client_id comes from your app at developer.spotify.com.
    spotify_client_id: str | None = None
    spotify_device: str | None = None  # device name to play on (part of the name is fine)
    spotify_playlist: str | None = None  # spotify:playlist:... ; empty = resume what was playing
    spotify_token_file: str = ".spotify_token.json"


@dataclass
class Config:
    camera: str = "0"  # camera index or video file path
    # TV corners in camera pixels: top-left, top-right, bottom-right, bottom-left.
    # None means "use the whole camera frame".
    tv_corners: list[list[float]] | None = None
    # Optional middle of each TV edge (top, right, bottom, left) for wide or
    # fisheye lenses whose image bends the screen's edges.
    tv_edge_midpoints: list[list[float]] | None = None
    # Optional manual logo box in work coordinates [x, y, w, h].
    logo_box: list[int] | None = None
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    controls: ControlsConfig = field(default_factory=ControlsConfig)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        det = DetectorConfig(**data.pop("detector", {}))
        ctl = ControlsConfig(**data.pop("controls", {}))
        return cls(detector=det, controls=ctl, **data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))
