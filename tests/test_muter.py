from admuter.detector import AD, SHOW
from admuter.muter import Muter


class FakeTV:
    def __init__(self, fail=False):
        self.presses = 0
        self.fail = fail

    def press_mute(self):
        if self.fail:
            raise RuntimeError("no TV")
        self.presses += 1


class FakeMusic:
    def __init__(self):
        self.log = []

    def play(self):
        self.log.append("play")

    def pause(self):
        self.log.append("pause")


def test_ad_then_show_mutes_and_unmutes_once():
    tv, music = FakeTV(), FakeMusic()
    m = Muter(tv, music)
    for s in [SHOW, AD, AD, AD, SHOW, SHOW]:
        m.on_state(s)
    assert tv.presses == 2
    assert music.log == ["play", "pause"]


def test_show_alone_never_touches_tv():
    tv, music = FakeTV(), FakeMusic()
    m = Muter(tv, music)
    m.on_state(SHOW)
    m.on_state("unknown")
    assert tv.presses == 0 and music.log == []


def test_failed_mute_is_not_undone_later():
    tv, music = FakeTV(fail=True), FakeMusic()
    m = Muter(tv, music)
    m.on_state(AD)
    tv.fail = False
    m.on_state(SHOW)
    assert tv.presses == 0  # never muted, so never pressed again
    assert music.log == ["play", "pause"]


def test_shutdown_restores_tv():
    tv = FakeTV()
    m = Muter(tv)
    m.on_state(AD)
    m.shutdown()
    assert tv.presses == 2
