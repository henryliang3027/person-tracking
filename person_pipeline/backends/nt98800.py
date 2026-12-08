"""Novatek NT98800 frame source: hardware decode in GStreamer + YOLO26 on the NPU (libnvtnpu.so via ctypes).

Counterpart of genio.py (MediaTek NNStreamer). The SDK's own GStreamer NPU element (nvtnpu) is not used: its YOLO26
post-process is fixed to a 640x640 input and decodes boxes inside the INT8 NPU (coarse, duplicate boxes). Instead:

    <file: filesrc ! qtdemux | rtsp: rtspsrc ! rtph264depay> ! h264parse ! v4l2h264dec ! v4l2convert
      ! video/x-raw,format=NV12,width=W,height=H (= the model input, e.g. 1920x960) ! [identity sync: files] ! tee
      tee. ! queue leaky ! appsink det_sink    -> worker thread: NV12 -> NPU (yolo26s, ltrb boxes decoded on the CPU)
                                                  + BGR for Re-ID crops -> FramePacket with its Detections
      tee. ! queue leaky ! appsink disp_sink   -> every decoded frame (NV12, converted only when the UI draws it)

The NPU model takes NV12 directly (compiled with YUV420 input, normalisation inside), so no colour conversion is
needed for detection. libnvtnpu.so (native/nt98800/nvt_npu_lib.c) serialises NPU calls, so the cameras share one model.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from ..capture import KEYFRAME_GATE, GStreamerSource, gate_until_keyframe, gst_parse_launch
from ..config import DetectorConfig, SourceConfig
from ..types import Detections, FramePacket

class _GstMapInfo(ctypes.Structure):
    _fields_ = [("memory", ctypes.c_void_p), ("flags", ctypes.c_int), ("data", ctypes.c_void_p),
                ("size", ctypes.c_size_t), ("maxsize", ctypes.c_size_t), ("user_data", ctypes.c_void_p * 4),
                ("_gst_reserved", ctypes.c_void_p * 4)]


_libgst = None


@contextlib.contextmanager
def gst_mapped(buf):
    """Map a Gst.Buffer for reading without copying: yields (address, size, uint8 numpy view of the data).
    PyGObject's buf.map() hands out info.data as a fresh bytes copy (2.7 MB per 1920x960 NV12 frame, read from the
    decoder's DMA buffer while holding the GIL); here the NPU / OpenCV read the mapped memory directly.
    The view is only valid inside the with block. hash(buf) is the GstBuffer* (PyGObject boxed pointer)."""
    global _libgst
    if _libgst is None:
        lib = ctypes.CDLL("libgstreamer-1.0.so.0")
        lib.gst_buffer_map.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GstMapInfo), ctypes.c_int]
        lib.gst_buffer_map.restype = ctypes.c_int
        lib.gst_buffer_unmap.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GstMapInfo)]
        _libgst = lib
    ptr = ctypes.c_void_p(hash(buf))
    info = _GstMapInfo()
    if not _libgst.gst_buffer_map(ptr, ctypes.byref(info), 1):  # GST_MAP_READ
        raise RuntimeError("gst_buffer_map failed")
    try:
        view = np.ctypeslib.as_array((ctypes.c_uint8 * info.size).from_address(info.data))
        yield info.data, info.size, view
    finally:
        _libgst.gst_buffer_unmap(ptr, ctypes.byref(info))


PERSON_CLASS_ID = 0
MAX_DET = 300
LIB_PATH = os.environ.get("NVTNPU_LIB", str(Path(__file__).resolve().parents[2] / "native" / "nt98800" / "libnvtnpu.so"))

_lib = None
_models: dict = {}  # model path -> NpuYolo26 (shared by every camera)
_models_lock = threading.Lock()


def _load_lib():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(LIB_PATH)
        lib.nn_open.restype = ctypes.c_void_p
        lib.nn_open.argtypes = [ctypes.c_char_p]
        for f in ("nn_input_w", "nn_input_h", "nn_input_yuv", "nn_num_outputs"):
            getattr(lib, f).argtypes = [ctypes.c_void_p]
        lib.nn_input_size.restype = ctypes.c_long
        lib.nn_input_size.argtypes = [ctypes.c_void_p]
        lib.nn_output_c.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.nn_output_len.restype = ctypes.c_long
        lib.nn_output_len.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.nn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.nn_yolo26.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.nn_close.argtypes = [ctypes.c_void_p]
        _lib = lib
    return _lib


class NpuModel:
    """Any compiled .bin: run() returns every output dequantised to float, shape (C, len)."""

    def __init__(self, path: str):
        self.lib = _load_lib()
        self.h = self.lib.nn_open(path.encode())
        if not self.h:
            raise RuntimeError(f"cannot open NPU model {path}")
        self.w, self.h_in = self.lib.nn_input_w(self.h), self.lib.nn_input_h(self.h)
        self.input_size = self.lib.nn_input_size(self.h)
        self.yuv = bool(self.lib.nn_input_yuv(self.h))
        self.out_shapes = [(self.lib.nn_output_c(self.h, i), self.lib.nn_output_len(self.h, i))
                           for i in range(self.lib.nn_num_outputs(self.h))]

    def run(self, data: np.ndarray) -> list[np.ndarray]:
        data = np.ascontiguousarray(data)
        if data.nbytes != self.input_size:
            raise ValueError(f"input of {data.nbytes} bytes, the model takes {self.input_size}")
        outs = [np.empty(s, np.float32) for s in self.out_shapes]
        ptrs = (ctypes.c_void_p * len(outs))(*[o.ctypes.data for o in outs])
        if self.lib.nn_run(self.h, data.ctypes.data, ptrs) != 0:
            raise RuntimeError("NPU run failed")
        return outs


class NpuYolo26(NpuModel):
    """YOLO26 cut to (class logits, boxes) and compiled with NV12 input; person boxes in model pixels."""

    def __init__(self, path: str, ltrb: bool):
        super().__init__(path)
        if not self.yuv:
            raise ValueError(f"{path}: expected a YUV420 (NV12) input model")
        self.ltrb = ltrb
        self._out = np.empty((MAX_DET, 6), np.float32)
        self._lock = threading.Lock()  # guards self._out (the library serialises the NPU itself)

    def detect(self, nv12, conf: float, iou: float, contain: float) -> Detections:
        """nv12: contiguous array of the model input size, or the address of such a frame (mapped GstBuffer)."""
        addr = nv12 if isinstance(nv12, int) else nv12.ctypes.data
        with self._lock:
            n = self.lib.nn_yolo26(self.h, addr, conf, iou, contain, PERSON_CLASS_ID, int(self.ltrb),
                                   self._out.ctypes.data, MAX_DET)
            if n < 0:
                raise RuntimeError("NPU yolo26 failed")
            d = self._out[:n].copy()
        return Detections(xyxy=d[:, :4], conf=d[:, 4], cls=d[:, 5])


def shared_yolo26(cfg: DetectorConfig) -> NpuYolo26:
    ltrb = cfg.box == "ltrb" or (cfg.box == "auto" and "ltrb" in Path(cfg.weights).name)
    with _models_lock:
        key = (cfg.weights, ltrb)
        if key not in _models:
            _models[key] = NpuYolo26(cfg.weights, ltrb)
            m = _models[key]
            print(f"[nt98800] {cfg.weights}: NPU input {m.w}x{m.h_in} NV12, boxes {'ltrb (CPU decode)' if ltrb else 'decoded'}")
        return _models[key]


class NvtNpuSource(GStreamerSource):
    def __init__(self, cfg: SourceConfig, detector_cfg: DetectorConfig):
        super().__init__(cfg)
        if not str(detector_cfg.weights).endswith(".bin") or not os.path.isfile(detector_cfg.weights):
            raise FileNotFoundError(f"source.backend nvtnpu needs detector.weights = a compiled .bin, got "
                                    f"{detector_cfg.weights!r}")
        self.det_cfg = detector_cfg
        self.model = shared_yolo26(detector_cfg)
        self.in_wh = (self.model.w, self.model.h_in)
        size = cfg.gst_size or list(self.in_wh)
        self.out_wh = (int(size[0]), int(size[1]))  # frames handed to tracking / Re-ID / display
        self._lock = threading.Lock()
        self._decoded = 0
        self._numbers: OrderedDict = OrderedDict()  # pts -> frame number (numbered before the leaky queues)
        self._display = None  # (seq, nv12, frame number, decode time)
        self._display_seq = 0
        self._display_bgr = (None, None)  # (seq, BGR) cache for latest_display()

    def _decode_str(self) -> str:
        url, (w, h) = self.cfg.url, self.in_wh
        if os.path.isfile(url):
            demux = "qtdemux" if url.lower().endswith((".mp4", ".mov", ".m4v")) else "tsdemux"
            src = f'filesrc location="{url}" ! {demux}'
        elif url.startswith("rtsp://"):
            src = f"rtspsrc location={url} latency=0 protocols={self.cfg.transport} drop-on-latency=true ! rtph264depay"
        else:
            raise ValueError(f"nvtnpu backend: H.264 file (.mp4 / .ts) or rtsp:// URL, got {url}")
        return (f"{src} ! h264parse name={KEYFRAME_GATE} config-interval=-1 ! "
                f"video/x-h264,stream-format=byte-stream,alignment=au ! v4l2h264dec ! v4l2convert ! "
                f"video/x-raw,format=NV12,width={w},height={h}")

    def _pipeline_str(self) -> str:
        is_file = os.path.isfile(self.cfg.url)
        return (
            f"{self._decode_str()} ! {'identity sync=true ! ' if is_file else ''}tee name=t_raw "
            f"t_raw. ! queue leaky=2 max-size-buffers=1 ! "
            f"appsink name=det_sink emit-signals=false sync=false max-buffers=1 drop=true "
            f"t_raw. ! queue leaky=2 max-size-buffers=2 ! "
            f"appsink name=disp_sink emit-signals=true sync=false max-buffers=1 drop=true"
        )

    # ---- helpers ----
    def _packed(self, view: np.ndarray):
        """Mapped NV12 data -> (view itself if it is exactly W x H x 1.5 bytes, else a repacked copy)."""
        w, h = self.in_wh
        if view.size == w * h * 3 // 2:
            return view
        stride = view.size * 2 // (h * 3)  # padded rows / planes
        y = view[: stride * h].reshape(h, stride)[:, :w]
        uv = view[stride * h: stride * h + stride * h // 2].reshape(h // 2, stride)[:, :w]
        return np.concatenate([y.reshape(-1), uv.reshape(-1)])

    def _bgr(self, nv12: np.ndarray) -> np.ndarray:
        w, h = self.in_wh
        bgr = cv2.cvtColor(nv12.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
        return bgr if self.out_wh == self.in_wh else cv2.resize(bgr, self.out_wh, interpolation=cv2.INTER_AREA)

    def _on_decoded(self, pad, info):
        from gi.repository import Gst

        buf = info.get_buffer()
        if buf is not None:
            with self._lock:
                self._numbers[buf.pts] = self._decoded
                self._decoded += 1
                while len(self._numbers) > 64:
                    self._numbers.popitem(last=False)
        return Gst.PadProbeReturn.OK

    def _number(self, pts) -> int:
        with self._lock:
            n = self._numbers.get(pts)
            if n is None:
                n = self._decoded
                self._decoded += 1
            return n

    def _on_display(self, sink):
        from gi.repository import Gst

        # keep only a reference to the newest frame; it is mapped and converted when the UI actually draws it
        # (the UI redraws ~10-30 times a second, the decoder delivers 30 frames a second per camera)
        sample = sink.emit("pull-sample")
        if sample is not None:
            n = self._number(sample.get_buffer().pts)
            with self._lock:
                self._display_seq += 1
                self._display = (self._display_seq, sample, n, time.monotonic())
        return Gst.FlowReturn.OK

    def latest_display(self):
        with self._lock:
            disp = self._display
        if disp is None:
            return None
        seq, sample, n, t = disp
        cached_seq, bgr = self._display_bgr
        if cached_seq != seq:
            with gst_mapped(sample.get_buffer()) as (_, _, view):
                bgr = self._bgr(self._packed(view))
            self._display_bgr = (seq, bgr)
        return seq, bgr, n, t

    # ---- decode thread + detection worker ----
    def _run(self) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        is_file = os.path.isfile(self.cfg.url)
        sx, sy = self.out_wh[0] / self.in_wh[0], self.out_wh[1] / self.in_wh[1]
        dc = self.det_cfg
        while self._running:
            try:
                pipeline = gst_parse_launch(self._pipeline_str())
            except Exception as e:
                print(f"[capture] cannot build gstreamer pipeline for {self.cfg.url}: {e}")
                self._finish()
                return
            det_sink = pipeline.get_by_name("det_sink")
            pipeline.get_by_name("disp_sink").connect("new-sample", self._on_display)
            pipeline.get_by_name("t_raw").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, self._on_decoded)
            gate_until_keyframe(pipeline)
            print(f"[capture] nvtnpu pipeline: {self._pipeline_str()}")
            pipeline.set_state(Gst.State.PLAYING)
            bus = pipeline.get_bus()
            eos = False
            while self._running:
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        print(f"[capture] gstreamer error: {err} ({dbg})")
                    eos = msg.type == Gst.MessageType.EOS
                    break
                sample = det_sink.emit("try-pull-sample", 200 * Gst.MSECOND)
                if sample is None:
                    continue
                if not self.fps:
                    ok_fr, num, den = sample.get_caps().get_structure(0).get_fraction("framerate")
                    self.fps = num / den if ok_fr and den else 0.0
                t_frame = time.monotonic()
                buf = sample.get_buffer()
                n = self._number(buf.pts)
                # zero copy: the NPU library and cvtColor read the decoder's buffer directly (no GIL held)
                with gst_mapped(buf) as (addr, _, view):
                    nv12 = self._packed(view)
                    dets = self.model.detect(addr if nv12 is view else nv12, dc.conf, dc.iou, dc.contain)
                    t_det = time.monotonic()
                    image = self._bgr(nv12)
                if sx != 1 or sy != 1:
                    dets = Detections(xyxy=dets.xyxy * np.array([sx, sy, sx, sy], np.float32), conf=dets.conf,
                                      cls=dets.cls)
                packet = FramePacket(image=image, frame_id=n, timestamp=t_frame, detections=dets,
                                     detect_ms=(t_det - t_frame) * 1000)
                with self._cond:
                    self._latest = packet
                    self._cond.notify_all()
            pipeline.set_state(Gst.State.NULL)
            with self._lock:
                self._numbers.clear()
            if is_file and (eos or not self._running):
                print("[capture] end of file")
                self._finish()
                return
            if self._running:
                print(f"[capture] stream lost, reconnecting in {self.cfg.reconnect_delay_s}s")
                time.sleep(self.cfg.reconnect_delay_s)
