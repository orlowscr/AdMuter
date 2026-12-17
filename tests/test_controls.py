import http.server
import json
import threading
import time

import pytest

from admuter.controls.spotify import Spotify, SpotifyError
from admuter.controls.tv import RokuTV


@pytest.fixture
def fake_roku():
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.send_response(403 if "deny" in self.server.mode else 200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    srv.mode = ""
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, hits
    srv.shutdown()


def test_roku_mute_sends_keypress(fake_roku):
    srv, hits = fake_roku
    RokuTV(f"http://127.0.0.1:{srv.server_port}/").press_mute()
    assert hits == ["/keypress/VolumeMute"]


def test_roku_refusal_explains_setting(fake_roku):
    srv, _ = fake_roku
    srv.mode = "deny"
    with pytest.raises(RuntimeError, match="Control by mobile apps"):
        RokuTV(f"http://127.0.0.1:{srv.server_port}").press_mute()


def make_spotify(tmp_path, **kw):
    tok = tmp_path / "tok.json"
    tok.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "expires_at": time.time() + 999}))
    sp = Spotify("cid", str(tok), **kw)
    calls = []

    def fake_call(method, path, body=None, query=None):
        calls.append((method, path, body, query))
        if path == "/me/player/devices":
            return {"devices": [{"id": "dev1", "name": "Ad Muter Box", "type": "Speaker"}]}
        return None

    sp._call = fake_call
    return sp, calls


def test_spotify_plays_playlist_once_then_resumes(tmp_path):
    sp, calls = make_spotify(tmp_path, device="muter", playlist="spotify:playlist:abc")
    sp.play()
    sp.pause()
    sp.play()
    plays = [c for c in calls if c[1] == "/me/player/play"]
    assert plays[0][2] == {"context_uri": "spotify:playlist:abc"}
    assert plays[0][3] == {"device_id": "dev1"}
    assert plays[1][2] is None


def test_spotify_unknown_device(tmp_path):
    sp, _ = make_spotify(tmp_path, device="kitchen")
    with pytest.raises(SpotifyError, match="not found"):
        sp.play()
