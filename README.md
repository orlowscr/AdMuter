# Ad Muter

Point a camera at your TV. When a commercial comes on, Ad Muter mutes the TV
and plays your Spotify. When the show comes back, the music stops and the TV
unmutes.

Right now it runs on a PC with a webcam. It watches the TV, decides about
ten times a second whether you're watching the show or an ad, and can mute
the TV and start/pause Spotify. The goal is a Raspberry Pi box with its own
camera, IR blaster and speaker.

## How detection works

TV networks keep a small logo (the "bug") in a corner of the screen during
programs and remove it during commercials. Ad Muter flattens the TV picture
out of the camera image, then looks at the four corners for edges that stay
put while everything else moves. Those form the logo. It then checks every
frame whether the logo is still there.

- Logo gone for 3 seconds: **ad** (1.5 seconds if a black frame came just before).
- Logo back for 2 seconds: **show**.
- No channel setup needed: the logo is learned in the first ~8 seconds, and a
  new logo is picked up after a channel change (~20-30 seconds).
- Score bugs, tickers and logos centered on the top or bottom edge work too.
- No logo at all: it falls back to the rhythm of black frames between ads
  (ads are 15/30/45/60 s long). Slower: mutes after the first ad.
- Safety net: if the logo is gone for over 5.5 minutes, it assumes the
  program has none, unmutes, and switches to the black-frame rhythm.

All the timings and thresholds are in `config.json` under `detector`.

## Setup (Windows, macOS or Linux)

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e .[dev]
```

## Try it without a camera

```
admuter demo
admuter --config recordings/demo.config.json evaluate recordings/demo.mp4 --preview
```

This makes a synthetic four-minute "TV through a webcam" video with two ad
breaks and scores the detector on it.

## Use it on your TV

1. **Calibrate.** Put the webcam where it sees the whole TV, then run
   `admuter calibrate` and click the four corners of the picture. With a
   wide-angle camera on top of the TV (the edges look curved), also click the
   middle of the top, right, bottom and left edges before pressing Enter.
   Use `--camera 1` (or 2...) if your TV camera isn't the first one, for
   example a phone connected with a webcam app.
2. **Watch it live.** `admuter run` shows the flattened picture, the learned
   logo (highlighted) and the current decision. Show/ad changes print in the
   terminal.
3. **Collect real footage.** `admuter record --minutes 60` saves to
   `recordings/`. Record a few shows on different channels with their ad breaks.
4. **Label it.** `admuter label recordings/<file>.mp4`. Press `a` where an ad
   break starts and `s` where the show comes back (space pauses, arrow keys
   skip 5 s, `,`/`.` skip a minute, `q` saves).
5. **Score it.** `admuter evaluate recordings/<file>.mp4` prints how many ad
   breaks were caught, how fast it muted and unmuted, and any false mutes.
   Per-frame scores go to `<file>.decisions.csv` for digging in.

## Mute the TV and play music

Watching only is the default. Add `--act` to `admuter run` to mute the TV and
play music during ads. Everything below goes in `config.json` under `controls`.

### TV mute

Mute is a toggle on most TVs, so Ad Muter presses it once when an ad starts,
and again when the show returns, but only if it was the one that muted.

**Roku TV over Wi-Fi (for testing on a PC).**

1. On the TV: Settings > System > Advanced system settings > Control by mobile
   apps, and allow network access.
2. `admuter tv-find` lists Roku TVs on your network.
3. Set `"tv_method": "roku"` and `"roku_host": "<the TV's IP>"`.
4. `admuter tv-test` mutes the TV for 3 seconds.

**IR blaster (the box).** An IR LED on the Pi replays your remote's mute
button, so it works with nearly any TV.

1. Wire an IR LED (through a transistor) to GPIO 18 and an IR receiver to
   GPIO 17, then add to `/boot/firmware/config.txt`:
   `dtoverlay=gpio-ir-tx,gpio_pin=18` and `dtoverlay=gpio-ir,gpio_pin=17`.
2. `sudo apt install v4l-utils`, then reboot.
3. `admuter ir-learn` and press MUTE on your TV remote, pointed at the receiver.
4. Set `"tv_method": "ir"` (check `ir_device` is the transmitter, usually
   `/dev/lirc0`) and run `admuter tv-test`.

### Spotify (Premium needed)

1. Go to <https://developer.spotify.com/dashboard>, create an app, choose
   "Web API", and add the redirect URI `http://127.0.0.1:8888/callback`.
2. Put its Client ID in `"spotify_client_id"`.
3. `admuter spotify-login` and sign in.
4. Open Spotify on the device that should play (your PC for now, the box
   later), run `admuter spotify-devices`, and set `"spotify_device"` to its name.
5. Optional: `"spotify_playlist": "spotify:playlist:..."` to start a playlist
   (shuffled) at the first ad. After that it resumes where it left off.

Example:

```json
"controls": {
  "tv_method": "roku",
  "roku_host": "192.168.1.42",
  "spotify_client_id": "your-client-id",
  "spotify_device": "DESKTOP",
  "spotify_playlist": "spotify:playlist:37i9dQZF1DX0XUsuxWHRQd"
}
```

Then: `admuter run --act`

## Tests

```
pytest
```

## Roadmap

1. Detection prototype (done, needs tuning on real footage)
2. Controls: Spotify, Roku Wi-Fi mute, IR blaster (done, needs testing on hardware)
3. Muter loop on real TV, tuning
4. Product: Raspberry Pi + camera + IR + speaker (the box as a Spotify
   Connect speaker), phone-friendly setup page
