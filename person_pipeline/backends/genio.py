"""MediaTek Genio (720) frame source: decode + YOLOv8 on the NPU inside one GStreamer / NNStreamer graph per camera.

Built like /py/MediaMTX/yolov8s_reidnet_neuron_rtsp_client_webcam.py on the board:

    <decode> ! videoscale (gst_size) ! videoconvert ! BGR ! [identity sync=true: files only] ! tee
      tee. ! queue leaky ! videoscale (imgsz) RGB ! tensor_converter ! tensor_transform (NCHW, /255)
           ! tensor_filter framework=neuronsdk model=<.dla> ! tensor_sink    -> raw heads (strides 8/16/32)
      tee. ! queue leaky ! appsink                                                      -> full frame (Re-ID crops)

Unlike the sample (which pairs the newest frame with the newest detections), the two branches are joined on the
buffer PTS, so the boxes always belong to the frame they are drawn on and cropped from. Each published FramePacket
carries its Detections; the pipeline then skips its own detector and goes straight to track / Re-ID / gallery.

The .dla is a raw-head YOLOv8 export from /py/NNstreamer (plain resize to detector.imgsz = the compiled input,
e.g. 640 or [1920, 960]; no letterbox; three float32 heads of 64 DFL + 80 class channels at strides 8/16/32).
Only the person channel is decoded.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np

from ..capture import GStreamerSource, gate_until_keyframe, gst_parse_launch
from ..config import DetectorConfig, SourceConfig
from ..types import Detections, FramePacket

REG_MAX = 16
NUM_CLASSES = 80
PERSON_CLASS_ID = 0
STRIDES = (8, 16, 32)  # one raw head per stride: (64 DFL + 80 class) x (h/stride) x (w/stride)
MAX_DET = 300
PENDING = 32  # frames / results kept while waiting for the other branch (~1 s at 30 fps: the 1920x960 .dla takes ~250 ms)


def input_wh(imgsz) -> tuple[int, int]:
    """detector.imgsz -> (w, h) of the .dla input: an int is square, [w, h] is as given."""
    if isinstance(imgsz, (list, tuple)):
        return int(imgsz[0]), int(imgsz[1])
    return int(imgsz), int(imgsz)


def decode_person(heads: list[np.ndarray], conf: float, iou: float, sx: float, sy: float,
                  in_wh: tuple[int, int] = (640, 640)) -> Detections:
    """Raw YOLOv8 heads -> person boxes in frame pixels (model space scaled by sx, sy), after NMS."""
    ch = 4 * REG_MAX + NUM_CLASSES
    logit_thr = np.log(conf / (1 - conf))  # sigmoid(x) >= conf  <=>  x >= logit(conf)
    grids = {(in_wh[1] // s) * (in_wh[0] // s) * ch: (in_wh[1] // s, in_wh[0] // s, s) for s in STRIDES}
    boxes, scores = [], []
    for arr in heads:
        if arr.size not in grids:
            raise ValueError(f"head of {arr.size} floats does not fit a {in_wh[0]}x{in_wh[1]} input "
                             f"(check detector.imgsz against the .dla)")
        gh, gw, stride = grids[arr.size]
        v = arr.reshape(ch, gh, gw)
        iy, ix = np.nonzero(v[4 * REG_MAX + PERSON_CLASS_ID] >= logit_thr)
        if len(iy) == 0:
            continue
        logits = v[4 * REG_MAX + PERSON_CLASS_ID, iy, ix]
        box = v[: 4 * REG_MAX, iy, ix].reshape(4, REG_MAX, -1)  # (coord, bin, K)
        box = np.exp(box - box.max(axis=1, keepdims=True))
        dist = (box * np.arange(REG_MAX, dtype=np.float32)[None, :, None]).sum(1) / box.sum(1)  # (4, K) l t r b
        ax, ay = ix + 0.5, iy + 0.5
        boxes.append(np.stack([ax - dist[0], ay - dist[1], ax + dist[2], ay + dist[3]], 1) * stride)
        scores.append(1 / (1 + np.exp(-logits)))
    if not boxes:
        return Detections.empty()
    xyxy, score = np.concatenate(boxes), np.concatenate(scores)
    ltwh = np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], 1)
    keep = np.asarray(cv2.dnn.NMSBoxes(ltwh.tolist(), score.tolist(), conf, iou), int).reshape(-1)
    keep = keep[np.argsort(-score[keep])][:MAX_DET]
    xyxy = xyxy[keep] * np.array([sx, sy, sx, sy], np.float32)
    return Detections(xyxy=xyxy.astype(np.float32), conf=score[keep].astype(np.float32),
                      cls=np.zeros(len(keep), np.float32))


class NnstreamerSource(GStreamerSource):
    def __init__(self, cfg: SourceConfig, detector_cfg: DetectorConfig):
        super().__init__(cfg)
        if not str(detector_cfg.weights).endswith(".dla") or not os.path.isfile(detector_cfg.weights):
            raise FileNotFoundError(f"source.backend nnstreamer needs detector.weights = a .dla file, got "
                                    f"{detector_cfg.weights!r}")
        self.det_cfg = detector_cfg
        self.in_wh = input_wh(detector_cfg.imgsz)  # must match the size the .dla was compiled for
        if detector_cfg.input_dtype not in ("float32", "uint8"):
            raise ValueError(f"detector.input_dtype {detector_cfg.input_dtype!r}: choose float32 or uint8")
        self._lock = threading.Lock()
        self._frames: OrderedDict = OrderedDict()  # pts -> (BGR image, arrival time)
        self._results: OrderedDict = OrderedDict()  # pts -> (Detections in model space scaled later, arrival)
        # every decoded frame is numbered at the tee (before the leaky queues), so FramePacket.frame_id is the source
        # frame number: gaps = frames dropped anywhere (camera.py's "dropped"), and a file's frame time stays right
        self._decoded = 0
        self._numbers: OrderedDict = OrderedDict()  # pts -> frame number
        self._display = None  # (seq, image, frame number, decode time) of the newest frame at the frame tap
        self._display_seq = 0

    def _pipeline_str(self) -> str:
        is_file = os.path.isfile(self.cfg.url)
        w, h = self.in_wh
        u8 = self.det_cfg.input_dtype == "uint8"
        out = ",".join(f"{w // s}:{h // s}:{4 * REG_MAX + NUM_CLASSES}:1" for s in STRIDES)
        return (
            f"{self._decode_str()} ! videoconvert n-threads={self.cfg.gst_convert_threads} ! "
            f"video/x-raw,format=BGR ! "
            # a file is played at its own fps (like a live camera); the leaky queues then drop what the NPU can't take
            f"{'identity sync=true ! ' if is_file else ''}tee name=t_raw "
            # ---- inference branch: resize to the model input, run the .dla on the APU (neuronsdk / NeuronRT) ----
            f"t_raw. ! queue leaky=2 max-size-buffers=2 ! videoconvert ! videoscale ! "
            f"video/x-raw,width={w},height={h},format=RGB ! tensor_converter ! "
            f"tensor_transform mode=transpose option=1:2:0:3 ! "
            # float32 .dla: pixels / 255 on the CPU; uint8 (INT8) .dla: the pixels as they are (scale 1/255 inside)
            f"{'tensor_transform mode=arithmetic option=typecast:float32,div:255.0 ! ' if not u8 else ''}"
            f"tensor_filter framework=neuronsdk name=nn model={self.det_cfg.weights} "
            f"inputtype={'uint8' if u8 else 'float32'} input={w}:{h}:3:1 "
            f"outputtype=float32,float32,float32 output={out} ! "
            f"tensor_sink name=res_sink "
            # ---- frame tap: full frame into Python for Re-ID crops / drawing ----
            f"t_raw. ! queue leaky=2 max-size-buffers={PENDING} ! "
            f"appsink name=frame_sink emit-signals=true sync=false max-buffers=2 drop=true"
        )

    # ---- streaming-thread callbacks ----
    def _on_frame(self, sink):
        from gi.repository import Gst

        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value("width"), s.get_value("height")
        if not self.fps:
            ok_fr, num, den = s.get_fraction("framerate")
            self.fps = num / den if ok_fr and den else 0.0
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            stride = info.size // h
            # BGR straight from videoconvert: one contiguous copy (BGRx -> BGR in numpy was ~11 ms a frame, at 30 fps)
            image = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, : w * 3].reshape(h, w, 3).copy()
        finally:
            buf.unmap(info)
        now = time.monotonic()
        with self._lock:
            n = self._numbers.get(buf.pts)
            if n is None:  # not numbered (should not happen): next number
                n = self._decoded
                self._decoded += 1
            self._display_seq += 1
            self._display = (self._display_seq, image, n, now)
        self._join(buf.pts, frame=(image, now, n))
        return Gst.FlowReturn.OK

    def _on_decoded(self, pad, info):
        """Pad probe at the tee: number every decoded frame before a leaky queue can drop it."""
        from gi.repository import Gst

        buf = info.get_buffer()
        if buf is not None:
            with self._lock:
                _put(self._numbers, buf.pts, self._decoded)  # 0-based, like the other sources' frame_id
                self._decoded += 1
        return Gst.PadProbeReturn.OK

    def latest_display(self):
        with self._lock:
            return self._display

    def _on_heads(self, sink, buffer):
        from gi.repository import Gst

        heads = []
        for i in range(buffer.n_memory()):
            mem = buffer.peek_memory(i)
            ok, info = mem.map(Gst.MapFlags.READ)
            if ok:
                try:
                    heads.append(np.frombuffer(info.data, np.float32).copy())
                finally:
                    mem.unmap(info)
        if len(heads) == len(STRIDES):
            self._join(buffer.pts, heads=(heads, time.monotonic()))

    def _join(self, pts, frame=None, heads=None) -> None:
        """Publish a frame once both its image and its detections have arrived (either can come first)."""
        with self._lock:
            if frame is not None:
                other = self._results.pop(pts, None)
                if other is None:
                    _put(self._frames, pts, frame)
                    return
                heads = other
            else:
                other = self._frames.pop(pts, None)
                if other is None:
                    _put(self._results, pts, heads)
                    return
                frame = other
            # anything older than a joined pts lost its partner to a leaky queue
            for d in (self._frames, self._results):
                for k in [k for k in d if k < pts]:
                    del d[k]
        image, t_frame, n = frame
        raw, t_heads = heads
        h, w = image.shape[:2]
        iw, ih = self.in_wh
        dets = decode_person(raw, self.det_cfg.conf, self.det_cfg.iou, w / iw, h / ih, self.in_wh)
        packet = FramePacket(image=image, frame_id=n, timestamp=t_frame, detections=dets,
                             detect_ms=max(t_heads - t_frame, 0.0) * 1000)
        with self._cond:
            self._latest = packet
            self._cond.notify_all()

    # ---- decode thread ----
    def _run(self) -> None:
        import gi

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
            pipeline.get_by_name("frame_sink").connect("new-sample", self._on_frame)
            pipeline.get_by_name("res_sink").connect("new-data", self._on_heads)
            pipeline.get_by_name("t_raw").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, self._on_decoded)
            gate_until_keyframe(pipeline)
            print(f"[capture] nnstreamer pipeline: {self._pipeline_str()}")
            pipeline.set_state(Gst.State.PLAYING)
            bus = pipeline.get_bus()
            eos = False
            while self._running:
                msg = bus.timed_pop_filtered(200 * Gst.MSECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is None:
                    continue
                if msg.type == Gst.MessageType.ERROR:
                    err, dbg = msg.parse_error()
                    print(f"[capture] gstreamer error: {err} ({dbg})")
                eos = msg.type == Gst.MessageType.EOS
                break
            pipeline.set_state(Gst.State.NULL)
            with self._lock:
                self._frames.clear()
                self._results.clear()
                self._numbers.clear()
            if is_file and (eos or not self._running):
                print("[capture] end of file")
                self._finish()
                return
            if self._running:
                print(f"[capture] stream lost, reconnecting in {self.cfg.reconnect_delay_s}s")
                time.sleep(self.cfg.reconnect_delay_s)


def _put(d: OrderedDict, key, value) -> None:
    d[key] = value
    while len(d) > PENDING:
        d.popitem(last=False)
