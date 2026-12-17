from admuter.config import Config
from admuter.detector import AD, AdDetector
from admuter.evaluate import evaluate
from admuter.synthetic import AD as A, SHOW as S, TV_CORNERS, generate


def run(timeline, seed=7):
    det = AdDetector(Config(tv_corners=TV_CORNERS))
    decisions, labels, last = [], [], None
    for t, frame, label in generate(timeline=timeline, seed=seed):
        decisions.append((t, det.process(t, frame).state))
        if label != last:
            labels.append((t, label))
            last = label
    return decisions, labels


def test_no_logo_program_uses_black_frame_rhythm():
    # A program with no logo; ad break of four ads, each starting on a black frame.
    timeline = [(S, 90, False, False)] + [(A, d, True) for d in (30, 15, 30, 30)] + [(S, 90, True, False)]
    decisions, labels = run(timeline)
    report = evaluate(decisions, labels)
    assert report.breaks_detected == 1
    assert report.false_mutes == []
    # Mutes once the second black frame confirms the rhythm (after the first ad).
    assert report.mute_delays_s[0] < 32
    # Unmutes within the rhythm timeout after the show returns.
    assert report.unmute_delays_s[0] < 37


def test_never_stays_muted_when_logo_disappears_for_good():
    # Logo channel, then a program with no logo (e.g. a channel change).
    timeline = [(S, 40, False, True), (S, 420, True, False)]
    det = AdDetector(Config(tv_corners=TV_CORNERS))
    states = [(t, det.process(t, f).state) for t, f, _ in generate(timeline=timeline, seed=8)]
    assert states[-1][1] != AD
    muted = [t for t, s in states if s == AD]
    assert muted and max(muted) - min(muted) <= Config().detector.max_break_s + 1
