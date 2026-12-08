"""Where the drawn view goes (display.sink / --sink).

    opencv   cv2.imshow window (Qt / GTK); on a Wayland desktop it goes through Xwayland. Keys: q quits.
    kmssink  full screen straight to the display controller (Novatek NT98800: nvt-drm, HDMI 1920x1080). The weston
             desktop is stopped while it runs and restarted afterwards (kmssink needs the display to itself).
    wayland  a full-screen waylandsink window on the running weston desktop (no Qt / X11 / Xwayland in between).

The view itself (gallery_ui.render) is the same in every mode; kmssink / wayland get it through a GStreamer
appsrc, converted BGR -> NV12 on the way. Views smaller than the screen are centred on black, larger ones scaled to fit.
"""

from __future__ import annotations

import glob
import os
import subprocess
import time

import cv2
import numpy as np

SINKS = ("opencv", "kmssink", "wayland")


class OpenCVSink:
    kind = "opencv"
    keys = True  # cv2.waitKey works (q quits)

    def __init__(self, window: str, fullscreen: bool, size: tuple[int, int] | None):
        self.window = window
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        elif size:
            cv2.resizeWindow(window, *size)

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(self.window, image)

    def close(self) -> None:
        cv2.destroyAllWindows()


class GstSink:
    """appsrc (BGR, any size) -> fit into the screen -> NV12 -> kmssink / waylandsink."""

    keys = False

    def __init__(self, kind: str, screen: tuple[int, int] = (1920, 1080), plane_id: int = 40,
                 convert_threads: int = 4):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        from .capture import gst_parse_launch

        self.Gst = Gst
        self.kind = kind
        self.sw, self.sh = screen
        self._stopped_weston = False
        if kind == "kmssink":
            self._take_display()
            sink = f"kmssink driver-name=nvt-drm plane-id={plane_id} skip-vsync=true sync=false"
        elif kind == "wayland":
            self._find_weston()
            sink = "waylandsink fullscreen=true sync=false"
        else:
            raise ValueError(f"display.sink {kind!r}: choose one of {SINKS}")
        self.desc = (
            f"appsrc name=src is-live=true format=time do-timestamp=true block=false max-buffers=2 leaky-type=downstream "
            f"caps=video/x-raw,format=BGR,width={self.sw},height={self.sh},framerate=0/1 ! "
            f"videoconvert n-threads={convert_threads} ! video/x-raw,format=NV12 ! {sink}"
        )
        self.pipeline = gst_parse_launch(self.desc)
        self.src = self.pipeline.get_by_name("src")
        self.pipeline.set_state(Gst.State.PLAYING)
        self._screen = np.zeros((self.sh, self.sw, 3), np.uint8)
        self._hdmi_set = kind != "kmssink"
        self._t0 = time.monotonic()
        print(f"[display] {kind}: {self.desc}")

    # ---- kmssink: the weston desktop must let go of the display ----
    def _take_display(self) -> None:
        if subprocess.run(["systemctl", "-q", "is-active", "weston"]).returncode == 0:
            print("[display] kmssink: stopping the weston desktop (restarted when this program ends)")
            subprocess.run(["systemctl", "stop", "weston"], check=False)
            self._stopped_weston = True
            for _ in range(20):
                if subprocess.run(["pgrep", "-x", "weston"], capture_output=True).returncode != 0:
                    break
                time.sleep(0.25)
            time.sleep(0.5)

    @staticmethod
    def _find_weston() -> None:
        """From ssh there is no WAYLAND_DISPLAY: use the weston service's socket (Novatek: /run/weston-runtime)."""
        if os.environ.get("WAYLAND_DISPLAY"):
            return
        for d in (os.environ.get("XDG_RUNTIME_DIR"), "/run/weston-runtime", "/run/user/0"):
            socks = sorted(glob.glob(f"{d}/wayland-[0-9]")) if d else []
            if socks:
                os.environ["XDG_RUNTIME_DIR"] = d
                os.environ["WAYLAND_DISPLAY"] = os.path.basename(socks[0])
                return
        raise RuntimeError("display.sink wayland: no weston socket found (is weston running?)")

    def _fit(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if (w, h) == (self.sw, self.sh):
            return image
        s = min(self.sw / w, self.sh / h, 1.0)
        if s < 1.0:
            image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        x, y = (self.sw - w) // 2, (self.sh - h) // 2
        self._screen[y:y + h, x:x + w] = image
        return self._screen

    def show(self, image: np.ndarray) -> None:
        Gst = self.Gst
        frame = np.ascontiguousarray(self._fit(image))
        buf = Gst.Buffer.new_wrapped(frame.tobytes())
        self.src.emit("push-buffer", buf)
        if not self._hdmi_set and time.monotonic() - self._t0 > 1.0:
            # the HDMI bridge (MS7210) needs its mode set once the plane is showing something
            subprocess.run(["config_ms7210.sh", f"{self.sw}x{self.sh}"], capture_output=True, check=False)
            self._hdmi_set = True

    def close(self) -> None:
        try:
            self.src.emit("end-of-stream")
            self.pipeline.set_state(self.Gst.State.NULL)
            self.pipeline.get_state(5 * self.Gst.SECOND)
        finally:
            if self.kind == "kmssink":
                # restart (not start): weston has to take the display back from kmssink. Only once this process
                # has exited: while it still holds /dev/dri, weston starts but never becomes DRM master (black
                # screen, "atomic: couldn't commit new state: Permission denied" in /var/log/weston.log)
                print("[display] the weston desktop restarts once this program has exited")
                subprocess.Popen(
                    ["sh", "-c", f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 0.2; done; sleep 0.5; "
                                 f"systemctl restart weston"],
                    start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)


def make_sink(kind: str, window: str, fullscreen: bool, size: tuple[int, int] | None):
    if kind == "opencv":
        return OpenCVSink(window, fullscreen, size)
    return GstSink(kind)
