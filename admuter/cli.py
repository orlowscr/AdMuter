"""Command line tools for the detection prototype.

    admuter calibrate   click the TV's corners in the camera image
    admuter record      save webcam footage of your TV to a video file
    admuter label       mark where ads start and end in a recording
    admuter run         watch live (or a file) and print show/ad decisions
    admuter evaluate    score the detector against your labels
    admuter demo        make a synthetic test video with labels

    admuter tv-find         find Roku TVs on your network
    admuter tv-test         press mute on the TV twice to check it works
    admuter ir-learn        record your remote's mute button (Raspberry Pi)
    admuter spotify-login   sign in to Spotify
    admuter spotify-devices list the devices Spotify can play on
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .capture import frames, open_source
from .config import Config
from .detector import AD, SHOW, AdDetector
from .evaluate import evaluate, load_labels, save_labels

STATE_COLORS = {SHOW: (80, 200, 80), AD: (60, 60, 230), "unknown": (180, 180, 180)}


def _load_config(path: str, camera: str | None = None) -> Config:
    cfg = Config.load(path) if Path(path).exists() else Config()
    if camera is not None:
        cfg.camera = camera
    return cfg


# -- calibrate ---------------------------------------------------------------
def cmd_calibrate(args) -> None:
    cfg = _load_config(args.config, args.camera)
    cap = open_source(cfg.camera)
    for _ in range(10):  # let auto exposure settle
        cap.read()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read from the camera.")

    names = ["top-left", "top-right", "bottom-right", "bottom-left",
             "middle of the top edge", "middle of the right edge",
             "middle of the bottom edge", "middle of the left edge"]
    points: list[list[float]] = []
    win = "Click the TV corners (r = restart, Enter = done, Esc = cancel)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 8:
            points.append([float(x), float(y)])

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        for i, p in enumerate(points):
            cv2.circle(view, (int(p[0]), int(p[1])), 6, (0, 255, 255) if i < 4 else (255, 200, 0), -1)
            if 0 < i < 4:
                cv2.line(view, tuple(map(int, points[i - 1])), tuple(map(int, p)), (0, 255, 255), 2)
        if len(points) >= 4:
            cv2.line(view, tuple(map(int, points[3])), tuple(map(int, points[0])), (0, 255, 255), 2)
        if len(points) == 8:
            msg = "Press Enter to save, r to redo"
        elif len(points) >= 4:
            msg = f"Enter to save, or for a curved picture click the {names[len(points)]}"
        else:
            msg = f"Click the {names[len(points)]} corner of the picture"
        cv2.putText(view, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            sys.exit("Cancelled.")
        if key == ord("r"):
            points.clear()
        if key in (13, 10) and len(points) in (4, 8):
            break
    cv2.destroyAllWindows()

    cfg.tv_corners = points[:4]
    cfg.tv_edge_midpoints = points[4:] if len(points) == 8 else None
    det = AdDetector(cfg)
    cv2.imshow("Flattened TV picture (any key to close)", det.rectify(frame))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cfg.save(args.config)
    print(f"Saved TV corners to {args.config}")


# -- record ------------------------------------------------------------------
def cmd_record(args) -> None:
    cfg = _load_config(args.config, args.camera)
    out = Path(args.out or f"recordings/tv-{time.strftime('%Y%m%d-%H%M%S')}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    limit = args.minutes * 60 if args.minutes else None
    print(f"Recording to {out}. Press q in the preview (or Ctrl+C) to stop.")
    try:
        for t, frame in frames(cfg.camera, max_fps=args.fps):
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            writer.write(frame)
            if not args.no_preview:
                small = cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1])))
                cv2.putText(small, f"REC {int(t) // 60:02d}:{int(t) % 60:02d}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Recording (q to stop)", small)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if limit and t >= limit:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Saved {out}")


# -- label -------------------------------------------------------------------
LABEL_HELP = [
    "space: play/pause   a: ad starts here   s: show starts here",
    "left/right: -/+5s   ,/. : -/+60s   u: undo last mark   q: save and quit",
]


def cmd_label(args) -> None:
    video = args.video
    out = Path(args.out or Path(video).with_suffix(".labels.csv"))
    labels: list[tuple[float, str]] = load_labels(out) if out.exists() else [(0.0, SHOW)]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    playing, speed = True, args.speed
    win = "Label ads"
    frame = None
    while True:
        if playing or frame is None:
            for _ in range(max(1, int(speed))):
                ok, f = cap.read()
                if not ok:
                    playing = False
                    break
                frame = f
        if frame is None:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        current = SHOW
        for lt, lab in labels:
            if lt <= t:
                current = lab
        view = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
        bar = np.zeros((90, view.shape[1], 3), np.uint8)
        cv2.putText(bar, f"{int(t) // 60:02d}:{t % 60:05.2f} / {int(total) // 60:02d}:{int(total) % 60:02d}"
                    f"   now: {current.upper()}   {'' if playing else '[paused]'}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, STATE_COLORS[current], 2)
        for i, line in enumerate(LABEL_HELP):
            cv2.putText(bar, line, (10, 52 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow(win, np.vstack([view, bar]))
        key = cv2.waitKeyEx(max(1, int(1000 / fps)) if playing else 50)
        k = key & 0xFF
        seek = None
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("a"):
            labels.append((t, AD))
        elif k == ord("s"):
            labels.append((t, SHOW))
        elif k == ord("u") and len(labels) > 1:
            labels.pop()
        elif key in (2424832, 65361):  # left arrow (Windows, Linux)
            seek = t - 5
        elif key in (2555904, 65363):  # right arrow
            seek = t + 5
        elif k == ord(","):
            seek = t - 60
        elif k == ord("."):
            seek = t + 60
        if seek is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seek) * 1000)
            frame = None
            ok, f = cap.read()
            if ok:
                frame = f
        labels.sort()
    cap.release()
    cv2.destroyAllWindows()
    save_labels(out, labels)
    print(f"Saved {len(labels)} marks to {out}")


# -- run / evaluate ------------------------------------------------------------
def _overlay(det: AdDetector, d) -> np.ndarray:
    view = det.last_work_frame.copy()
    lt = det.logo
    if lt.template is not None:
        x, y, w, h = lt.rois[lt.template_corner]
        mask = lt.template
        tint = view[y : y + h, x : x + w]
        tint[mask] = (0.5 * tint[mask] + [0, 127, 127]).astype(np.uint8)
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (0, 200, 255), 1)
    color = STATE_COLORS[d.state]
    cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), color, 6)
    score = "-" if d.score is None else f"{d.score:.2f}"
    cv2.putText(view, f"{d.state.upper()}  logo {score}{'  BLACK' if d.black else ''}",
                (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return view


def _run(source: str, cfg: Config, preview: bool, log_path: str | None, fps: float, quiet: bool = False,
         muter=None):
    det = AdDetector(cfg)
    decisions = []
    log = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w", newline="")
        w = csv.writer(log)
        w.writerow(["t", "state", "logo_score", "black", "corner"])
    try:
        for t, frame in frames(source, max_fps=fps):
            d = det.process(t, frame)
            decisions.append((t, d.state))
            if log:
                w.writerow([f"{t:.2f}", d.state, "" if d.score is None else f"{d.score:.3f}", int(d.black), d.corner])
            if d.changed and not quiet:
                print(f"[{int(t) // 60:02d}:{t % 60:05.2f}] {d.state.upper():7s} ({d.reason})", flush=True)
            if d.changed and muter is not None:
                muter.on_state(d.state)
            if preview:
                cv2.imshow("Ad Muter (q to quit)", _overlay(det, d))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if muter is not None:
            muter.shutdown()
        if log:
            log.close()
        if preview:
            cv2.destroyAllWindows()
    return decisions


def _make_muter(cfg: Config):
    from .controls.spotify import Spotify
    from .controls.tv import make_tv
    from .muter import Muter

    c = cfg.controls
    tv = make_tv(c)
    music = None
    if c.spotify_client_id:
        music = Spotify(c.spotify_client_id, c.spotify_token_file, c.spotify_device, c.spotify_playlist)
    else:
        print("Spotify isn't set up, so ads will only mute the TV.")
    return Muter(tv, music)


def cmd_run(args) -> None:
    cfg = _load_config(args.config)
    source = args.source if args.source is not None else cfg.camera
    muter = _make_muter(cfg) if args.act else None
    if not args.act:
        print("Watching only. Add --act to mute the TV and play music during ads.")
    _run(source, cfg, not args.no_preview, args.log, args.fps, muter=muter)


# -- controls setup --------------------------------------------------------------
def cmd_tv_find(args) -> None:
    from .controls.tv import RokuTV, discover_roku

    urls = discover_roku()
    if not urls:
        print("No Roku TVs found. Check the PC and TV are on the same network.")
        return
    for url in urls:
        info = RokuTV(url).device_info()
        import re

        name = re.search(r"<user-device-name>(.*?)<", info) or re.search(r"<model-name>(.*?)<", info)
        print(f"{url}  {name.group(1) if name else ''}")
    host = urls[0].split("//")[1].split(":")[0]
    print(f"\nTo use the first one, set controls.tv_method to \"roku\" and controls.roku_host to \"{host}\".")


def cmd_tv_test(args) -> None:
    from .controls.tv import make_tv

    cfg = _load_config(args.config)
    tv = make_tv(cfg.controls)
    print("Pressing mute...")
    tv.press_mute()
    time.sleep(3)
    print("Pressing mute again to unmute...")
    tv.press_mute()
    print("Done. Did the TV mute for 3 seconds?")


def cmd_ir_learn(args) -> None:
    from .controls.tv import learn_ir

    cfg = _load_config(args.config)
    out = cfg.controls.ir_code_file
    print(f"Point your TV remote at the IR receiver and press MUTE once (listening on {args.receiver})...")
    learn_ir(args.receiver, out)
    print(f"Saved the mute button to {out}. Set controls.tv_method to \"ir\" and run `admuter tv-test`.")


def cmd_spotify_login(args) -> None:
    from .controls.spotify import login

    cfg = _load_config(args.config)
    if not cfg.controls.spotify_client_id:
        sys.exit("Set controls.spotify_client_id in your config first (see README).")
    login(cfg.controls.spotify_client_id, cfg.controls.spotify_token_file, open_browser=not args.no_browser)


def cmd_spotify_devices(args) -> None:
    from .controls.spotify import Spotify

    cfg = _load_config(args.config)
    c = cfg.controls
    sp = Spotify(c.spotify_client_id, c.spotify_token_file)
    devices = sp.devices()
    if not devices:
        print("No devices. Open Spotify on the device you want to use, then try again.")
    for d in devices:
        print(f"{'*' if d.get('is_active') else ' '} {d['name']}  ({d['type']})")
    print("\nSet controls.spotify_device to the name (or part of it) of the one to use.")


def cmd_evaluate(args) -> None:
    cfg = _load_config(args.config)
    labels_path = args.labels or str(Path(args.video).with_suffix(".labels.csv"))
    labels = load_labels(labels_path)
    log = args.log or str(Path(args.video).with_suffix(".decisions.csv"))
    decisions = _run(args.video, cfg, args.preview, log, args.fps, quiet=not args.verbose)
    print(evaluate(decisions, labels).summary())
    print(f"Per-frame decisions written to {log}")


def cmd_demo(args) -> None:
    from .synthetic import TV_CORNERS, write_video

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = out.with_suffix(".labels.csv")
    write_video(str(out), str(labels))
    # Keep the demo's settings separate so it never replaces your real camera setup.
    demo_cfg = out.with_suffix(".config.json")
    Config(camera=str(out), tv_corners=TV_CORNERS).save(demo_cfg)
    print(f"Wrote {out}, {labels} and {demo_cfg}.\nTry: admuter --config {demo_cfg} evaluate {out} --preview")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="admuter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.json", help="config file (default: config.json)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("calibrate", help="click the TV's corners in the camera image")
    s.add_argument("--camera", help="camera index (0, 1, ...) or video file")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("record", help="record webcam footage of the TV")
    s.add_argument("--camera")
    s.add_argument("--out", help="output .mp4 (default: recordings/tv-<time>.mp4)")
    s.add_argument("--fps", type=float, default=15.0)
    s.add_argument("--minutes", type=float, help="stop after this many minutes")
    s.add_argument("--no-preview", action="store_true")
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("label", help="mark ads in a recording")
    s.add_argument("video")
    s.add_argument("--out", help="labels CSV (default: <video>.labels.csv)")
    s.add_argument("--speed", type=float, default=1.0, help="playback speed-up (whole numbers)")
    s.set_defaults(func=cmd_label)

    s = sub.add_parser("run", help="detect ads live from the camera (or a video file)")
    s.add_argument("--source", help="camera index or video file (default: camera from config)")
    s.add_argument("--fps", type=float, default=10.0)
    s.add_argument("--log", help="write per-frame decisions to this CSV")
    s.add_argument("--no-preview", action="store_true")
    s.add_argument("--act", action="store_true", help="actually mute the TV and play music")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("evaluate", help="score the detector on a labelled recording")
    s.add_argument("video")
    s.add_argument("--labels", help="labels CSV (default: <video>.labels.csv)")
    s.add_argument("--log", help="per-frame decisions CSV (default: <video>.decisions.csv)")
    s.add_argument("--fps", type=float, default=10.0)
    s.add_argument("--preview", action="store_true")
    s.add_argument("--verbose", action="store_true", help="print each show/ad change")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("demo", help="make a synthetic test video with labels")
    s.add_argument("--out", default="recordings/demo.mp4")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("tv-find", help="find Roku TVs on your network")
    s.set_defaults(func=cmd_tv_find)
    s = sub.add_parser("tv-test", help="press mute twice to check TV control")
    s.set_defaults(func=cmd_tv_test)
    s = sub.add_parser("ir-learn", help="record your remote's mute button (Pi with IR receiver)")
    s.add_argument("--receiver", default="/dev/lirc1", help="IR receiver device (default /dev/lirc1)")
    s.set_defaults(func=cmd_ir_learn)
    s = sub.add_parser("spotify-login", help="sign in to Spotify")
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(func=cmd_spotify_login)
    s = sub.add_parser("spotify-devices", help="list devices Spotify can play on")
    s.set_defaults(func=cmd_spotify_devices)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.func(args)


if __name__ == "__main__":
    main()
