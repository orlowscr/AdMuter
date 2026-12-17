# Ad Muter

Point a camera at your TV. When a commercial comes on, Ad Muter mutes the TV
and plays your Spotify. When the show comes back, the music stops and the TV
unmutes.

This is the **detection prototype**: it watches the TV through a webcam and
decides, about ten times a second, whether you're watching the show or an ad.
TV muting and Spotify come next.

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
- It never mutes before it has learned a logo.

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
admuter evaluate recordings/demo.mp4 --preview
```

This makes a synthetic four-minute "TV through a webcam" video with two ad
breaks and scores the detector on it.

## Use it on your TV

1. **Calibrate.** Put the webcam where it sees the whole TV, then run
   `admuter calibrate` and click the four corners of the picture.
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

## Tests

```
pytest
```

## Roadmap

1. Detection prototype (this)
2. Controls: Spotify Web API, TV mute via HDMI-CEC or IR
3. The muter loop connecting the two
4. Product: Raspberry Pi + camera, phone-friendly setup page, installer
