"""Pipeline orchestrator (Facade): sources -> batched detect -> per-camera track / Re-ID / gallery -> outputs.

The YOLO and Re-ID models are loaded once and shared by every camera. Each loop takes the newest frame from every
camera that has one, runs YOLO once on that batch, then hands each camera its own detections (see camera.py).
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2

from .camera import CameraStream
from .config import CameraConfig, PipelineConfig
from .detector import PersonDetector
from .gallery import make_galleries
from .reid import ReIDExtractor
from .track_update_contract import TickClock, parse_video_name
from .types import FramePacket

TICK_PERIOD = Fraction(1, 3)  # track-update batches every 1/3 s (5 frames at 15 fps), see track_update_contract.py

IDLE_SLEEP_S = 0.002  # no camera has a new frame yet: wait this long before polling again


def _save_path(base: str | None, cam: CameraConfig, n_cameras: int) -> str | None:
    """output.mp4 -> output.mp4 for one camera, output_cam1.mp4 / output_cam2.mp4 for several.
    A path without a file extension is a folder: each camera is saved as <source video name>.mp4 in it
    (live streams, which have no file name, use the camera name)."""
    if not base:
        return base
    p = Path(base)
    if not p.suffix:
        src = Path(cam.url)
        stem = src.stem if "://" not in cam.url and src.is_file() else cam.name
        out = p / f"{stem}.mp4"
        if src.is_file() and out.resolve() == src.resolve():  # never overwrite the source video
            out = p / f"{stem}_annotated.mp4"
        return str(out)
    if n_cameras == 1:
        return base
    return str(p.with_name(f"{p.stem}_{cam.name}{p.suffix}"))


class PersonPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        n = len(cfg.cameras)
        print(f"[pipeline] loading models for {n} camera(s): {', '.join(c.name for c in cfg.cameras)}")
        self.detector = PersonDetector(cfg.detector)
        self.detector.warmup(batch=n)
        self.reid = ReIDExtractor(cfg.reid)
        self.service = None
        self.tz = ZoneInfo(cfg.record.timezone)
        use_service = cfg.gallery.mode == "shared" and bool(cfg.gallery.service_url)
        # With the service, each camera keeps its own gallery (person_id) and the service hands out the global IDs.
        gal_cfg = replace(cfg.gallery, mode="per_camera") if use_service else cfg.gallery
        galleries = make_galleries(gal_cfg, [c.name for c in cfg.cameras])
        how = f" via service {cfg.gallery.service_url}" if use_service else " (in-process)" * (cfg.gallery.mode == "shared")
        print(f"[pipeline] gallery mode: {cfg.gallery.mode}{how}")
        self.cameras = [
            CameraStream(cam, cfg, self.reid, _save_path(cfg.display.save_path, cam, n), gal)
            for cam, gal in zip(cfg.cameras, galleries)
        ]
        self._camera_ids = {}  # CameraStream -> camera_id sent to the service
        self._video_start = {}  # CameraStream -> local start time of a video file (frame time = start + k / fps)
        self._clocks = {}  # CameraStream -> its own TickClock (all anchored at whole UTC seconds, so they agree)
        if use_service:
            self._setup_service()
        self._running = False

    def _setup_service(self) -> None:
        from .gallery_service import GalleryServiceClient

        for cam in self.cameras:
            cid = cam.cam.camera_id or cam.name
            named = parse_video_name(cam.cam.url, self.tz) if os.path.isfile(cam.cam.url) else None
            if named:
                if named[0] != cid:
                    print(f"[pipeline] {cam.name}: camera_id {named[0]} from the file name (config says {cid!r})")
                cid = named[0]
                self._video_start[cam] = named[1]
            self._camera_ids[cam] = cid
            self._clocks[cam] = TickClock(TICK_PERIOD)
        ids = list(self._camera_ids.values())
        if len(set(ids)) != len(ids):
            raise ValueError(f"camera_ids must be unique for the gallery service, got {ids}")
        self.service = GalleryServiceClient(self.cfg.gallery.service_url, ids, self.tz, TickClock(TICK_PERIOD),
                                            reset=self.cfg.gallery.service_reset)
        for cam in self.cameras:
            cam.count_people = self.service.__len__

    def _frame_time(self, cam: CameraStream, packet: FramePacket) -> datetime:
        """Video file: start + frame index / fps (start from the file name, else from the first frame's wall clock).
        Live stream: wall clock at decode."""
        decoded = datetime.now(self.tz) - timedelta(seconds=time.monotonic() - packet.timestamp)
        if cam.source is None or not os.path.isfile(cam.cam.url):
            return decoded
        if cam not in self._video_start:
            self._video_start[cam] = decoded - timedelta(seconds=packet.frame_id / (cam.source.fps or 15.0))
        return self._video_start[cam] + timedelta(seconds=packet.frame_id / (cam.source.fps or 15.0))

    def _process(self, cam: CameraStream, packet: FramePacket, dets, detect_ms: float):
        if self.service is None:
            return cam.process(packet, dets, detect_ms)
        cid = self._camera_ids[cam]
        ts = self._frame_time(cam, packet)
        n = self._clocks[cam].due(ts)
        result = cam.process(packet, dets, detect_ms, tick=n is not None)  # tick frames: embed every clean track
        if n is not None:
            self.service.add(cid, n, result, ts)  # records carry the local person_id; sent in the background
        result.person_ids = self.service.global_ids(cid, result)  # display / Cupola show the global IDs
        return result

    def run(self) -> None:
        for cam in self.cameras:
            cam.start()
        last_report = time.monotonic()
        self._running = True
        try:
            while self._running:
                batch = [(cam, p) for cam in self.cameras if (p := cam.poll()) is not None]
                if not batch:
                    if all(cam.finished for cam in self.cameras):
                        break  # every video file has ended
                    time.sleep(IDLE_SLEEP_S)
                    continue

                t = time.perf_counter()
                dets_list = self.detector.detect([packet.image for _, packet in batch])
                detect_ms = (time.perf_counter() - t) * 1000  # one shared call for the whole batch

                for (cam, packet), dets in zip(batch, dets_list):
                    cam.output(self._process(cam, packet, dets, detect_ms))

                if self.cfg.display.show and cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                now = time.monotonic()
                if now - last_report >= self.cfg.logging.stats_interval_s:
                    for cam in self.cameras:
                        if (line := cam.stats_line()) is not None:
                            print(line)
                    if self.service is not None:
                        print(self.service.stats_line())
                    last_report = now
        finally:
            if self.service is not None:
                self.service.close()
            for cam in self.cameras:
                cam.stop()
            if self.cfg.display.show:
                cv2.destroyAllWindows()

    def stop(self) -> None:
        self._running = False
