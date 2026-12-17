"""Act on detector decisions: mute the TV and play music during ads."""

from __future__ import annotations

import logging

from .detector import AD, SHOW

log = logging.getLogger(__name__)


class Muter:
    """On ad: press mute, start music. On show: stop music, press mute again
    to unmute, but only if we were the ones who muted."""

    def __init__(self, tv, music=None):
        self.tv = tv
        self.music = music
        self.we_muted = False
        self.music_playing = False

    def on_state(self, state: str) -> None:
        if state == AD:
            self._start_ad()
        elif state == SHOW:
            self._end_ad()

    def _start_ad(self) -> None:
        if not self.we_muted:
            try:
                self.tv.press_mute()
                self.we_muted = True
                log.info("TV muted")
            except Exception as e:  # keep watching even if a command fails
                log.error("Couldn't mute the TV: %s", e)
        if self.music and not self.music_playing:
            try:
                self.music.play()
                self.music_playing = True
                log.info("Music playing")
            except Exception as e:
                log.error("Couldn't start music: %s", e)

    def _end_ad(self) -> None:
        if self.music and self.music_playing:
            try:
                self.music.pause()
                log.info("Music paused")
            except Exception as e:
                log.error("Couldn't pause music: %s", e)
            self.music_playing = False
        if self.we_muted:
            try:
                self.tv.press_mute()
                log.info("TV unmuted")
            except Exception as e:
                log.error("Couldn't unmute the TV: %s", e)
            self.we_muted = False

    def shutdown(self) -> None:
        """Leave the TV as we found it."""
        self._end_ad()
