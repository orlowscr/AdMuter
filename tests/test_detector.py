import numpy as np
import pytest

from admuter.config import Config, DetectorConfig
from admuter.detector import AD, SHOW, AdDetector
from admuter.evaluate import evaluate, label_at
from admuter.synthetic import TV_CORNERS, generate


@pytest.fixture(scope="module")
def synthetic_run():
    det = AdDetector(Config(tv_corners=TV_CORNERS))
    decisions, labels, last = [], [], None
    for t, frame, label in generate(seed=3):
        decisions.append((t, det.process(t, frame).state))
        if label != last:
            labels.append((t, label))
            last = label
    return decisions, labels


def test_catches_every_ad_break_without_false_mutes(synthetic_run):
    report = evaluate(*synthetic_run)
    assert report.breaks == 2
    assert report.breaks_detected == 2
    assert report.false_mutes == []
    assert max(report.mute_delays_s) < 6.0
    assert max(report.unmute_delays_s) < 5.0
    assert report.accuracy > 0.9


def test_never_mutes_during_warmup(synthetic_run):
    decisions, _ = synthetic_run
    assert all(state != AD for t, state in decisions if t < 10)


def test_static_screen_without_logo_stays_unknown():
    det = AdDetector(Config())
    frame = np.full((360, 640, 3), 90, np.uint8)
    for i in range(150):
        d = det.process(i / 10, frame)
    assert d.state == "unknown"


def test_short_fade_to_black_does_not_mute():
    cfg = Config(tv_corners=TV_CORNERS)
    det = AdDetector(cfg)
    gen = generate(timeline=[(SHOW, 30, False)], seed=5)
    black = np.full((540, 960, 3), 5, np.uint8)
    for t, frame, _ in gen:
        if 20.0 <= t < 21.0:  # one second fade to black mid-show
            frame = black
        d = det.process(t, frame)
        assert d.state != AD, f"muted at {t:.1f}s"


def test_label_at():
    labels = [(0.0, SHOW), (10.0, AD), (20.0, SHOW)]
    assert label_at(labels, 5) == SHOW
    assert label_at(labels, 10) == AD
    assert label_at(labels, 25) == SHOW


def test_config_round_trip(tmp_path):
    cfg = Config(camera="1", tv_corners=[[0, 0], [1, 0], [1, 1], [0, 1]],
                 detector=DetectorConfig(ad_confirm_s=4.0))
    path = tmp_path / "c.json"
    cfg.save(path)
    loaded = Config.load(path)
    assert loaded == cfg


def test_top_mounted_wide_lens_camera():
    from admuter.synthetic import top_view_calibration

    corners, mids = top_view_calibration()
    det = AdDetector(Config(tv_corners=corners, tv_edge_midpoints=mids))
    decisions, labels, last = [], [], None
    for t, frame, label in generate(seed=4, view="top"):
        decisions.append((t, det.process(t, frame).state))
        if label != last:
            labels.append((t, label))
            last = label
    report = evaluate(decisions, labels)
    assert report.breaks_detected == 2
    assert report.false_mutes == []
    assert max(report.mute_delays_s) < 6.0
