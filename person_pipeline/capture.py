"""Frame sources (Strategy pattern): every backend decodes in a background thread and keeps only the newest frame.

Keeping one frame instead of a queue is what keeps latency flat: when inference is slower than the stream, old frames
are dropped instead of piling up, so the pipeline always works on the most recent image.
"""

from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .config import SourceConfig
from .types import FramePacket


def scale_frame(image: np.ndarray, size) -> np.ndarray:
    """Scale a decoded frame down to size = [w, h] (source.gst_size); empty size or a frame no larger: unchanged."""
    if not size or image.shape[1] <= size[0]:
        return image
    return cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)


class FrameSource(ABC):
    """Background decoder that exposes the latest frame."""

    def __init__(self, cfg: SourceConfig):
        self.cfg = cfg
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._last_returned_id = -1
        self._frame_count = 0
        self._running = False
        self._finished = False  # file sources: reached end of file
        self._thread: threading.Thread | None = None
        self.fps: float = 0.0  # stream fps reported by the source (0 if unknown)

    # ---- public API ----
    def start(self) -> FrameSource:
        self._running = True
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()
        return self

    def read(self, timeout: float = 1.0) -> FramePacket | None:
        """Block until a frame newer than the last one returned arrives; None on timeout or end of stream."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: (self._latest is not None and self._latest.frame_id != self._last_returned_id)
                or self._finished
                or not self._running,
                timeout,
            )
            if not ok or self._latest is None or self._latest.frame_id == self._last_returned_id:
                return None
            self._last_returned_id = self._latest.frame_id
            return self._latest

    def latest_display(self) -> tuple[int, np.ndarray, int, float] | None:
        """(seq, image, frame number, decode time) of the newest decoded frame, also the ones that skipped detection,
        for showing the video at its own frame rate; None if this source has no such frames (seq bumps per frame)."""
        return None

    @property
    def finished(self) -> bool:
        return self._finished

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---- for subclasses ----
    def _publish(self, image) -> None:
        packet = FramePacket(image=image, frame_id=self._frame_count, timestamp=time.monotonic())
        self._frame_count += 1
        with self._cond:
            self._latest = packet  # replace, never queue
            self._cond.notify_all()

    def _finish(self) -> None:
        with self._cond:
            self._finished = True
            self._cond.notify_all()

    @abstractmethod
    def _run(self) -> None:
        """Decode loop; call self._publish(bgr_image) for every frame until self._running is False."""


class OpenCVSource(FrameSource):
    """FFmpeg through cv2.VideoCapture. Works with the pip OpenCV build; reconnects when the stream drops.

    A local file is played at its own fps (not as fast as possible) so offline tests behave like a live stream.
    """

    def _open(self) -> cv2.VideoCapture:
        if os.path.isfile(self.cfg.url):
            # Local files must not use nobuffer: it drops the packets read while probing the stream, which include
            # the first keyframe, so decoding starts on a P-frame ("first frame is no keyframe") and shows gray blocks.
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.cfg.transport}|fflags;nobuffer|flags;low_delay"
            )
        cap = cv2.VideoCapture(self.cfg.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some FFmpeg builds; the drop-old-frames design covers it
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        return cap

    def _run(self) -> None:
        is_file = os.path.isfile(self.cfg.url)
        while self._running:
            cap = self._open()
            if not cap.isOpened():
                print(f"[capture] cannot open {self.cfg.url}, retrying in {self.cfg.reconnect_delay_s}s")
                time.sleep(self.cfg.reconnect_delay_s)
                continue
            print(f"[capture] opened {self.cfg.url} ({self.fps:.1f} fps, opencv/ffmpeg)")
            period = 1.0 / self.fps if is_file and self.fps > 0 else 0.0
            next_t = time.monotonic()
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break
                self._publish(scale_frame(frame, self.cfg.gst_size))
                if period:  # pace file playback to real time
                    next_t += period
                    time.sleep(max(0.0, next_t - time.monotonic()))
            cap.release()
            if is_file:
                print("[capture] end of file")
                self._finish()
                return
            if self._running:
                print(f"[capture] stream lost, reconnecting in {self.cfg.reconnect_delay_s}s")
                time.sleep(self.cfg.reconnect_delay_s)


_GST_LOCK = threading.Lock()  # Gst.init / parse_launch from several camera threads at once races on the plugin
                              # registry ("no element decodebin" for one camera); build pipelines one at a time


def gst_parse_launch(description: str):
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    with _GST_LOCK:
        Gst.init(None)
        return Gst.parse_launch(description)


class GStreamerSource(FrameSource):
    """GStreamer through PyGObject, ending in appsink drop=true max-buffers=1.

    - rtsp:// URL: rtspsrc latency=0 ! `gst_decode` (decoder plugins named in config, see README).
    - Local video file: filesrc ! decodebin (any codec, e.g. MPEG-4 Part 2 -> avdec_mpeg4), played at its own fps
      (appsink sync=true) so offline tests behave like a live stream; end of file finishes the source.
    - Other URL (rtmp://, http://, ...): uridecodebin.
    `gst_size: [w, h]` scales right after decoding, before the BGR conversion: on the MediaTek Genio board,
    converting 3840x1920 to BGR costs far more than decoding, so a working resolution keeps two cameras real-time.
    """

    def _decode_str(self) -> str:
        """Source and decoder, scaled to gst_size; ends in raw video of any format."""
        url = self.cfg.url
        size = self.cfg.gst_size
        if self.cfg.hw_decode and url.startswith("rtsp://"):
            # VDEC decode + MDP scale / BGR: nothing on the CPU. The VDEC aborts on a P-frame before the first SPS/PPS
            # (a live stream starts mid-GOP): gate_until_keyframe() drops everything before the first keyframe
            wh = f"width={size[0]},height={size[1]}," if size else ""
            return (
                f"rtspsrc location={url} latency=0 protocols={self.cfg.transport} drop-on-latency=true ! "
                f"rtph264depay ! h264parse name={KEYFRAME_GATE} config-interval=-1 ! "
                f"video/x-h264,stream-format=byte-stream,alignment=au ! v4l2h264dec ! v4l2convert ! "
                f"video/x-raw,{wh}format=BGR"
            )
        if os.path.isfile(url):
            src = f'filesrc location="{url}" ! decodebin'
        elif url.startswith("rtsp://"):
            src = (
                f"rtspsrc location={url} latency=0 protocols={self.cfg.transport} drop-on-latency=true ! "
                f"{self.cfg.gst_decode}"
            )
        else:
            src = f"uridecodebin uri={url}"
        return f"{src} ! videoscale ! video/x-raw,width={size[0]},height={size[1]}" if size else src

    def _pipeline_str(self) -> str:
        sync = "true" if os.path.isfile(self.cfg.url) else "false"
        return (
            f"{self._decode_str()} ! videoconvert n-threads={self.cfg.gst_convert_threads} ! "
            f"video/x-raw,format=BGR ! appsink name=sink emit-signals=false sync={sync} max-buffers=1 drop=true"
        )

    def _run(self) -> None:
        import gi
        import numpy as np

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        is_file = os.path.isfile(self.cfg.url)
        while self._running:
            try:
                pipeline = gst_parse_launch(self._pipeline_str())
            except Exception as e:  # missing plugin / bad pipeline: retrying would fail the same way
                print(f"[capture] cannot build gstreamer pipeline for {self.cfg.url}: {e}")
                self._finish()
                return
            sink = pipeline.get_by_name("sink")
            gate_until_keyframe(pipeline)
            pipeline.set_state(Gst.State.PLAYING)
            bus = pipeline.get_bus()
            print(f"[capture] gstreamer pipeline: {self._pipeline_str()}")
            eos = False
            while self._running:
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        print(f"[capture] gstreamer error: {err} ({dbg})")
                    eos = msg.type == Gst.MessageType.EOS
                    break
                sample = sink.emit("try-pull-sample", 500 * Gst.MSECOND)
                if sample is None:
                    continue
                buf = sample.get_buffer()
                s = sample.get_caps().get_structure(0)
                w, h = s.get_value("width"), s.get_value("height")
                if not self.fps:
                    ok_fr, num, den = s.get_fraction("framerate")
                    self.fps = num / den if ok_fr and den else 0.0
                ok, info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    stride = info.size // h  # rows can be padded
                    rows = np.frombuffer(info.data, np.uint8).reshape(h, stride)
                    self._publish(rows[:, : w * 3].reshape(h, w, 3).copy())
                finally:
                    buf.unmap(info)
            pipeline.set_state(Gst.State.NULL)
            if is_file and (eos or not self._running):
                print("[capture] end of file")
                self._finish()
                return
            if self._running:
                print(f"[capture] stream lost, reconnecting in {self.cfg.reconnect_delay_s}s")
                time.sleep(self.cfg.reconnect_delay_s)


KEYFRAME_GATE = "keyframe_gate"  # name of the h264parse a hardware-decode pipeline gates


def gate_until_keyframe(pipeline) -> None:
    """Drop the H.264 access units before the first keyframe at the element named KEYFRAME_GATE, if there is one."""
    from gi.repository import Gst

    parse = pipeline.get_by_name(KEYFRAME_GATE)
    if parse is None:
        return
    seen = [False]

    def probe(pad, info):
        buf = info.get_buffer()
        if not seen[0]:
            if buf is None or buf.has_flags(Gst.BufferFlags.DELTA_UNIT):
                return Gst.PadProbeReturn.DROP
            seen[0] = True
        return Gst.PadProbeReturn.OK

    parse.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, probe)


_BACKENDS = {"opencv": OpenCVSource, "gstreamer": GStreamerSource}


def create_frame_source(cfg: SourceConfig, detector_cfg=None) -> FrameSource:
    """Factory: pick the backend named in config. `nnstreamer` (MediaTek Genio) also runs YOLO inside the
    GStreamer graph, so it needs the detector config and its packets carry the detections."""
    if cfg.backend == "nnstreamer":
        from .backends.genio import NnstreamerSource

        return NnstreamerSource(cfg, detector_cfg)
    if cfg.backend == "nvtnpu":
        from .backends.nt98800 import NvtNpuSource

        return NvtNpuSource(cfg, detector_cfg)
    try:
        return _BACKENDS[cfg.backend](cfg)
    except KeyError:
        raise ValueError(
            f"unknown source.backend {cfg.backend!r}, choose from {list(_BACKENDS) + ['nnstreamer', 'nvtnpu']}"
        ) from None
