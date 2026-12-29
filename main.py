"""Run the person detection -> tracking -> Re-ID -> gallery pipeline.

    python main.py                                      # every camera in the config (configs/amd.yaml)
    python main.py --source ../videos/test1.mp4         # one camera, offline test on a file
    python main.py --source ../videos/a.mp4 ../videos/b.mp4   # two cameras (also accepts a.mp4,b.mp4)
    python main.py --no-show --save out.mp4             # headless, record out_cam1.mp4, out_cam2.mp4
    python main.py --source a.mp4 b.mp4 --gallery shared   # same person, same ID on every camera: global IDs from
                                                           # the gallery service (gallery.service_url, port 8765)
    python main.py --source a.mp4 b.mp4 --gallery shared --gallery-service none   # in-process shared gallery
    python main.py --source a.mp4 b.mp4 --sink kmssink    # NT98800: full screen straight to HDMI (Ctrl+C stops)
    python main.py --source a.mp4 b.mp4 --gallery shared --floorplan   # everybody on the 2D floor plan, right of the videos
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

from person_pipeline import CameraConfig, PersonPipeline, load_config
from person_pipeline.config import REPO_ROOT, default_config_path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=default_config_path(),
                   help="config file (default: ./config.yaml if present, else configs/amd.yaml)")
    p.add_argument(
        "--source",
        nargs="+",
        help="RTSP URLs or video files, one per camera, separated by spaces or commas; replaces the cameras' urls "
        "in order and runs only that many cameras",
    )
    p.add_argument("--backend", choices=["opencv", "gstreamer"], help="override source.backend")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    p.add_argument("--save", help="record the annotated video to this path (one file per camera)")
    p.add_argument("--gallery", choices=["per_camera", "shared"], help="override gallery.mode")
    p.add_argument(
        "--gallery-service",
        metavar="URL",
        help="shared mode: shared-gallery service URL (overrides gallery.service_url); 'none' = in-process gallery",
    )
    p.add_argument("--no-cupola", action="store_true", help="do not push boxes to Cupola")
    p.add_argument(
        "--sink",
        choices=["opencv", "kmssink", "wayland"],
        help="override display.sink: opencv = cv2.imshow window (q quits); kmssink = full screen straight to HDMI "
        "(NT98800; stops the weston desktop while running, restarts it after); wayland = full-screen waylandsink on "
        "the weston desktop. kmssink / wayland: stop with Ctrl+C",
    )
    p.add_argument(
        "--layout",
        choices=["cameras", "portrait", "landscape"],
        help="override display.layout: cameras = one window per camera; portrait (1200x1920, Genio 720 panel) / "
        "landscape (1920x1080) = both cameras in one window (+ the shared gallery panel with --gallery shared)",
    )
    p.add_argument(
        "--box-type",
        choices=["combined", "separated"],
        help="override display.box_type (portrait / landscape layout): combined = one box per track colored by ID; "
        "separated = red track box + ID, green detection box + confidence",
    )
    p.add_argument(
        "--floorplan",
        nargs="?",
        const=str(REPO_ROOT / "configs" / "floorplan.yaml"),
        metavar="FILE",
        help="show everybody's position on the 2D floor plan in place of the shared gallery's table and assignment log "
        "(--layout cameras: in a window of its own); only with --gallery shared. FILE: calibration, default "
        "configs/floorplan.yaml",
    )
    return p.parse_args()


def override_sources(cameras: list[CameraConfig], sources: list[str]) -> list[CameraConfig]:
    """Camera i gets sources[i]; keeps its name and Cupola target. Extra sources become cams without Cupola push."""
    urls = [u.strip() for arg in sources for u in arg.split(",") if u.strip()]
    out = []
    for i, url in enumerate(urls):
        url = os.path.abspath(url) if os.path.isfile(url) else url
        out.append(replace(cameras[i], url=url) if i < len(cameras) else CameraConfig(name=f"cam{i + 1}", url=url))
    return out


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.source:
        cfg.cameras = override_sources(cfg.cameras, args.source)
    if args.backend:
        cfg.source.backend = args.backend
    if args.no_show:
        cfg.display.show = False
    if args.sink:
        cfg.display.sink = args.sink
    # kmssink / wayland find the screen themselves; only the opencv window needs DISPLAY / WAYLAND_DISPLAY
    if cfg.display.show and cfg.display.sink == "opencv" and sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print("[main] no DISPLAY / WAYLAND_DISPLAY (e.g. over ssh): running without a window")
        cfg.display.show = False
    if args.gallery:
        cfg.gallery.mode = args.gallery
    if args.gallery_service is not None:
        cfg.gallery.service_url = "" if args.gallery_service.lower() in ("", "none") else args.gallery_service
    if args.no_cupola:
        cfg.cupola.enabled = False
    if args.layout:
        cfg.display.layout = args.layout
    if args.box_type:
        cfg.display.box_type = args.box_type
    if args.floorplan:
        cfg.display.floorplan = os.path.abspath(args.floorplan)
    if args.save:
        cfg.display.save_path = os.path.abspath(args.save)

    pipeline = PersonPipeline(cfg)

    def on_signal(signum, _frame):
        print(f"[main] {signal.Signals(signum).name}, stopping")
        pipeline.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)

    pipeline.run()


if __name__ == "__main__":
    main()
