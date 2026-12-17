"""Start and pause Spotify with the Spotify Web API (needs Spotify Premium).

Sign-in uses the Authorization Code flow with PKCE, so only a client ID is
needed, no client secret. Create an app at https://developer.spotify.com/dashboard,
add the redirect URI http://127.0.0.1:8888/callback, and put its client ID in
config.json under controls.spotify_client_id.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import logging
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

log = logging.getLogger(__name__)

AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
API = "https://api.spotify.com/v1"
REDIRECT_URI = "http://127.0.0.1:8888/callback"
SCOPES = "user-read-playback-state user-modify-playback-state"


class SpotifyError(RuntimeError):
    pass


def _post_form(url: str, data: dict) -> dict:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise SpotifyError(f"Spotify sign-in failed: {e.code} {e.read().decode(errors='replace')}") from e


def login(client_id: str, token_file: str, open_browser: bool = True) -> None:
    """Interactive sign-in. Opens the browser and waits for the redirect."""
    verifier = secrets.token_urlsafe(64)[:128]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    url = AUTH_URL + "?" + urllib.parse.urlencode(
        dict(
            client_id=client_id,
            response_type="code",
            redirect_uri=REDIRECT_URI,
            code_challenge_method="S256",
            code_challenge=challenge,
            scope=SCOPES,
            state=state,
        )
    )
    result: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            result.update({k: v[0] for k, v in q.items()})
            ok = "code" in q and q.get("state", [""])[0] == state
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            msg = "Signed in to Spotify. You can close this tab." if ok else "Spotify sign-in failed."
            self.wfile.write(f"<h2>{msg}</h2>".encode())

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 8888), Handler)
    print("Opening Spotify sign-in in your browser. If it doesn't open, visit:\n" + url)
    if open_browser:
        webbrowser.open(url)
    while "code" not in result and "error" not in result:
        server.handle_request()
    server.server_close()
    if "error" in result or result.get("state") != state:
        raise SpotifyError(f"Spotify sign-in failed: {result.get('error', 'state mismatch')}")

    token = _post_form(
        TOKEN_URL,
        dict(
            grant_type="authorization_code",
            code=result["code"],
            redirect_uri=REDIRECT_URI,
            client_id=client_id,
            code_verifier=verifier,
        ),
    )
    token["expires_at"] = time.time() + token.get("expires_in", 3600) - 60
    Path(token_file).write_text(json.dumps(token))
    print(f"Saved Spotify sign-in to {token_file}")


class Spotify:
    def __init__(self, client_id: str, token_file: str, device: str | None = None, playlist: str | None = None):
        if not client_id:
            raise SpotifyError("Set controls.spotify_client_id in config.json (see README).")
        self.client_id = client_id
        self.token_file = Path(token_file)
        if not self.token_file.exists():
            raise SpotifyError("Not signed in to Spotify. Run `admuter spotify-login`.")
        self.token = json.loads(self.token_file.read_text())
        self.device_query = device
        self.playlist = playlist
        self._device_id: str | None = None
        self._started_playlist = False

    # -- plumbing ---------------------------------------------------------
    def _access_token(self) -> str:
        if time.time() >= self.token.get("expires_at", 0):
            new = _post_form(
                TOKEN_URL,
                dict(grant_type="refresh_token", refresh_token=self.token["refresh_token"], client_id=self.client_id),
            )
            new.setdefault("refresh_token", self.token["refresh_token"])
            new["expires_at"] = time.time() + new.get("expires_in", 3600) - 60
            self.token = new
            self.token_file.write_text(json.dumps(new))
        return self.token["access_token"]

    def _call(self, method: str, path: str, body: dict | None = None, query: dict | None = None):
        url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = json.dumps(body).encode() if body is not None else (b"" if method in ("PUT", "POST") else None)
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self._access_token()}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            raise SpotifyError(f"Spotify {method} {path} failed: {e.code} {detail}") from e

    # -- devices ----------------------------------------------------------
    def devices(self) -> list[dict]:
        return (self._call("GET", "/me/player/devices") or {}).get("devices", [])

    def _device(self) -> str | None:
        if not self.device_query:
            return None  # whatever device is active
        if self._device_id:
            return self._device_id
        q = self.device_query.lower()
        for d in self.devices():
            if q in d["name"].lower() or q == d["id"]:
                self._device_id = d["id"]
                return d["id"]
        raise SpotifyError(
            f"Spotify device {self.device_query!r} not found. Open Spotify on it, "
            "then check `admuter spotify-devices`."
        )

    # -- playback ---------------------------------------------------------
    def play(self) -> None:
        device = self._device()
        query = {"device_id": device} if device else None
        body = None
        if self.playlist and not self._started_playlist:
            body = {"context_uri": self.playlist}
        try:
            self._call("PUT", "/me/player/play", body, query)
        except SpotifyError as e:
            if "404" in str(e):
                # Device went to sleep or changed id: look it up again once.
                self._device_id = None
                device = self._device()
                self._call("PUT", "/me/player/play", body, {"device_id": device} if device else None)
            else:
                raise
        if body:
            self._started_playlist = True
            try:
                self._call("PUT", "/me/player/shuffle", query={"state": "true", **(query or {})})
            except SpotifyError as e:
                log.debug("Couldn't turn on shuffle: %s", e)

    def pause(self) -> None:
        device = self._device()
        try:
            self._call("PUT", "/me/player/pause", query={"device_id": device} if device else None)
        except SpotifyError as e:
            # Already paused is fine.
            if "403" not in str(e):
                raise
