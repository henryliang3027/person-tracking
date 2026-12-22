"""YOLO on its own thread(s), so detection of the next frame overlaps tracking / Re-ID of this one (detector.worker).

With detector.worker off, the main loop runs YOLO -> track -> Re-ID one after the other, so a frame costs their sum.
Here a worker takes each camera's newest decoded frame, detects it and hands the main loop a packet that already
carries its detections (as the NT98800 / Genio sources do), so the main loop only tracks, embeds and identifies.

    per_camera  one thread and one YOLO model per camera, one frame per inference (as on NT98800)
    batch       one thread and one model for every camera: the newest frame of each camera in one batched inference

Each stage keeps only the newest frame (the decoder's and this one), so a slow stage drops frames instead of queueing.
FramePacket.timestamp stays the decode time, so latency still counts from decoding; detect_ms is the inference call.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Callable

from .capture import FrameSource
from .types import FramePacket

MODES = ("off", "per_camera", "batch")
IDLE_SLEEP_S = 0.002  # batch mode: no camera has a new frame yet


class DetectedSource(FrameSource):
    """One camera's source as the main loop sees it: packets come from a DetectionWorker, with their detections."""

    def __init__(self, inner: FrameSource):
        super().__init__(inner.cfg)
        self.inner = inner  # the decoding source (already started)

    @property
    def fps(self) -> float:
        return self.inner.fps

    @fps.setter
    def fps(self, value) -> None:  # FrameSource.__init__ sets it; the inner source owns the real value
        pass

    def start(self) -> DetectedSource:
        self._running = True  # the inner source is started by CameraStream, the worker by the pipeline
        return self

    def stop(self) -> None:
        self._running = False
        self.inner.stop()
        with self._cond:
            self._cond.notify_all()

    def publish(self, packet: FramePacket) -> None:
        with self._cond:
            self._latest = packet  # replace, never queue
            self._cond.notify_all()

    def _run(self) -> None:  # no thread of its own: the worker publishes into it
        pass


class DetectionWorker:
    def __init__(self, mode: str, make_detector: Callable, n_cameras: int):
        if mode not in MODES[1:]:
            raise ValueError(f"detector.worker {mode!r}: choose one of {MODES}")
        self.mode = mode
        if mode == "per_camera":  # an Ultralytics model is not safe to share between threads: one per camera
            self.detectors = [make_detector() for _ in range(n_cameras)]
            for d in self.detectors:
                d.warmup(batch=1)
        else:
            self.detectors = [make_detector()]
            self.detectors[0].warmup(batch=n_cameras)
        self._threads: list[threading.Thread] = []
        self._running = False
        self.error: BaseException | None = None

    def start(self, views: list[DetectedSource]) -> None:
        self._running = True
        if self.mode == "per_camera":
            jobs = [(f"detect-{i + 1}", self._run_one, (v, d)) for i, (v, d) in enumerate(zip(views, self.detectors))]
        else:
            jobs = [("detect-batch", self._run_batch, (views, self.detectors[0]))]
        for name, fn, args in jobs:
            t = threading.Thread(target=self._guard, args=(fn, views, *args), name=name, daemon=True)
            t.start()
            self._threads.append(t)
        print(f"[detect] YOLO on {len(self._threads)} worker thread(s), mode {self.mode}")

    def stop(self) -> None:
        self._running = False
        for t in self._threads:
            t.join(timeout=5)

    def _guard(self, fn, views, *args) -> None:
        try:
            fn(*args)
        except BaseException as e:  # surface the error and end the run instead of hanging on a dead worker
            self.error = e
            print(f"[detect] worker failed: {e!r}")
            for v in views:
                v._finish()
            raise

    def _run_one(self, view: DetectedSource, detector) -> None:
        while self._running:
            packet = view.inner.read(timeout=0.2)
            if packet is None:
                if view.inner.finished:
                    break
                continue
            t = time.perf_counter()
            dets = detector.detect([packet.image])[0]
            view.publish(replace(packet, detections=dets, detect_ms=(time.perf_counter() - t) * 1000))
        view._finish()

    def _run_batch(self, views: list[DetectedSource], detector) -> None:
        while self._running:
            batch = [(v, p) for v in views if (p := v.inner.read(timeout=0)) is not None]
            if not batch:
                if all(v.inner.finished for v in views):
                    break
                time.sleep(IDLE_SLEEP_S)
                continue
            t = time.perf_counter()
            dets_list = detector.detect([p.image for _, p in batch])
            ms = (time.perf_counter() - t) * 1000  # one shared call for the batch
            for (v, p), dets in zip(batch, dets_list):
                v.publish(replace(p, detections=dets, detect_ms=ms))
        for v in views:
            v._finish()
