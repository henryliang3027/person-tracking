#!/usr/bin/env python3
"""Play a video file on the Genio 720 screen with GStreamer (decodebin -> waylandsink).

    python3 play.py                                   # default clip, full screen, once
    python3 play.py ./51_205_20261201_184542_184642.mp4 --loop
    python3 play.py --window                          # not full screen
Over ssh, put WAYLAND_DISPLAY=wayland-1 XDG_RUNTIME_DIR=/run/user/1000 in front. Ctrl+C to stop.
"""
import argparse
import os
import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

DEFAULT = "/py/integrate/51_203_20261201_184542_184642.mp4"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?", default=DEFAULT)
    p.add_argument("--loop", action="store_true", help="start again at the end")
    p.add_argument("--window", action="store_true", help="window instead of full screen")
    args = p.parse_args()
    path = os.path.abspath(args.video)
    if not os.path.isfile(path):
        print(f"no such file: {path}")
        return 1

    Gst.init(None)
    pipeline = Gst.parse_launch(
        f'filesrc location="{path}" ! decodebin ! videoconvert ! waylandsink name=sink sync=true'
    )
    loop = GLib.MainLoop()

    def on_message(bus, msg):
        if msg.type == Gst.MessageType.EOS:
            if args.loop:
                pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)
            else:
                loop.quit()
        elif msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print(f"error: {err} ({dbg})")
            loop.quit()

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_message)
    print(f"playing {path}")
    pipeline.set_state(Gst.State.PLAYING)
    pipeline.get_state(5 * Gst.SECOND)  # the wayland window exists only once the first frame is shown
    if not args.window:
        pipeline.get_by_name("sink").set_property("fullscreen", True)
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
