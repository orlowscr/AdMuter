"""Mute the TV.

Mute on most TVs is a toggle: pressing it again unmutes. So the muter only
presses it to undo a mute it made itself.

Two ways to press it:

* RokuTV: over Wi-Fi with Roku's External Control Protocol. Good for testing
  on a Roku TV before IR hardware exists. The TV needs
  Settings > System > Advanced system settings > Control by mobile apps
  set to allow network access.
* IRBlaster: an IR LED on the Raspberry Pi (the kernel's gpio-ir-tx driver,
  /dev/lirc0) replays the mute button recorded from the TV's own remote, so it
  works with any TV that has an IR remote.
"""

from __future__ import annotations

import logging
import re
import shutil
import socket
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


class TV:
    def press_mute(self) -> None:
        raise NotImplementedError


class NoTV(TV):
    def press_mute(self) -> None:
        log.info("(no TV control configured: would press mute)")


# -- Roku over Wi-Fi -----------------------------------------------------------
def discover_roku(timeout: float = 3.0) -> list[str]:
    """Find Roku devices on the local network. Returns base URLs like
    http://192.168.1.20:8060/"""
    msg = (
        "M-SEARCH * HTTP/1.1\r\n"
        "Host: 239.255.255.250:1900\r\n"
        'Man: "ssdp:discover"\r\n'
        "ST: roku:ecp\r\n\r\n"
    ).encode()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    sock.settimeout(timeout)
    found: list[str] = []
    try:
        sock.sendto(msg, ("239.255.255.250", 1900))
        while True:
            data, _ = sock.recvfrom(4096)
            m = re.search(rb"(?im)^location:\s*(\S+)", data)
            if m:
                url = m.group(1).decode()
                if url not in found:
                    found.append(url)
    except socket.timeout:
        pass
    finally:
        sock.close()
    return found


class RokuTV(TV):
    def __init__(self, host: str | None = None):
        if host:
            self.base = host if host.startswith("http") else f"http://{host}:8060/"
        else:
            urls = discover_roku()
            if not urls:
                raise RuntimeError(
                    "No Roku TV found on the network. Set controls.roku_host to the TV's IP "
                    "(Settings > Network > About)."
                )
            self.base = urls[0]
        if not self.base.endswith("/"):
            self.base += "/"

    def _keypress(self, key: str) -> None:
        req = urllib.request.Request(self.base + f"keypress/{key}", data=b"", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise RuntimeError(
                    "The Roku TV refused the command. On the TV, go to Settings > System > "
                    "Advanced system settings > Control by mobile apps and allow network access."
                ) from e
            raise

    def device_info(self) -> str:
        with urllib.request.urlopen(self.base + "query/device-info", timeout=3) as resp:
            return resp.read().decode(errors="replace")

    def press_mute(self) -> None:
        self._keypress("VolumeMute")


# -- IR blaster on the Pi ------------------------------------------------------
def _ir_ctl() -> str:
    path = shutil.which("ir-ctl")
    if not path:
        raise RuntimeError("ir-ctl not found. On the Pi: sudo apt install v4l-utils")
    return path


def learn_ir(receiver: str, out_file: str, timeout_s: float = 15.0) -> None:
    """Record one button press from a remote pointed at the IR receiver."""
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [_ir_ctl(), "-d", receiver, "--one-shot", f"--receive={out_file}"],
        check=True,
        timeout=timeout_s,
    )
    if not Path(out_file).read_text().strip():
        raise RuntimeError("Nothing was received. Point the remote at the receiver and try again.")


class IRBlaster(TV):
    def __init__(self, device: str, code_file: str):
        self.device = device
        self.code_file = code_file
        if not Path(code_file).exists():
            raise RuntimeError(f"No recorded mute code at {code_file}. Run `admuter ir-learn` first.")

    def press_mute(self) -> None:
        subprocess.run([_ir_ctl(), "-d", self.device, f"--send={self.code_file}"], check=True, timeout=5)


def make_tv(controls) -> TV:
    method = (controls.tv_method or "none").lower()
    if method == "roku":
        return RokuTV(controls.roku_host)
    if method == "ir":
        return IRBlaster(controls.ir_device, controls.ir_code_file)
    if method == "none":
        return NoTV()
    raise ValueError(f"Unknown tv_method {controls.tv_method!r} (use roku, ir or none)")
