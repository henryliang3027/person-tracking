"""Pipeline orchestrator (Facade): sources -> batched detect -> per-camera track / Re-ID / gallery -> outputs.

The YOLO and Re-ID models are loaded once and shared by every camera. Each loop takes the newest frame from every
camera that has one, runs YOLO once on that batch, then hands each camera its own detections (see camera.py).
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2

from .camera import CameraStream
from .config import CameraConfig, PipelineConfig
from .detect_worker import DetectedSource, DetectionWorker
from .detector import PersonDetector  # ultralytics is imported only when a detector is created
from .recorder import VideoRecorder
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
        # nnstreamer (MediaTek Genio): YOLO runs on the NPU inside each camera's GStreamer graph, frames arrive with
        # their detections, so no detector is loaded here
        self.detector = None
        self._det_worker = None  # detector.worker: YOLO on its own thread(s), overlapping track / Re-ID (detect_worker.py)
        if cfg.source.backend not in ("nnstreamer", "nvtnpu"):
            if cfg.detector.worker == "off":
                self.detector = PersonDetector(cfg.detector)
                self.detector.warmup(batch=n)
            else:
                self._det_worker = DetectionWorker(cfg.detector.worker, lambda: PersonDetector(cfg.detector), n)
        self.reid = ReIDExtractor(cfg.reid)
        self.service = None
        self.tz = ZoneInfo(cfg.record.timezone)
        use_service = cfg.gallery.mode == "shared" and bool(cfg.gallery.service_url)
        # With the service, each camera keeps its own gallery (person_id) and the service hands out the global IDs.
        gal_cfg = replace(cfg.gallery, mode="per_camera") if use_service else cfg.gallery
        galleries = make_galleries(gal_cfg, [c.name for c in cfg.cameras])
        how = f" via service {cfg.gallery.service_url}" if use_service else " (in-process)" * (cfg.gallery.mode == "shared")
        print(f"[pipeline] gallery mode: {cfg.gallery.mode}{how}")
        # gallery_ui.Layout when both cameras share one window (simulate.py's layout); the shared gallery's table and
        # assignments are drawn next to them only with the gallery service (per_camera has no global IDs)
        self.layout = None
        self._ui_panel = use_service
        from .display_sink import SINKS

        if cfg.display.sink not in SINKS:
            raise ValueError(f"display.sink {cfg.display.sink!r}: choose one of {SINKS}")
        if cfg.display.show and cfg.display.sink != "opencv" and (cfg.display.layout == "cameras" or n != 2):
            if n == 2:
                print(f"[pipeline] display.sink {cfg.display.sink} shows one combined view: layout landscape")
                cfg.display.layout = "landscape"
            else:
                print(f"[pipeline] display.sink {cfg.display.sink} needs two cameras; using opencv windows")
                cfg.display.sink = "opencv"
        self._sink = None  # display_sink.OpenCVSink / GstSink of the combined view (UI thread)
        self._ui_show_s = 0.0  # time spent handing frames to the display
        # nothing to show or record: skip the combined view (its drawing costs ~50-80 ms a frame on an edge CPU)
        if cfg.display.layout != "cameras" and (cfg.display.show or cfg.display.save_path):
            from .gallery_ui import LAYOUTS

            if cfg.display.layout not in LAYOUTS:
                raise ValueError(f"display.layout {cfg.display.layout!r}: choose cameras or one of {sorted(LAYOUTS)}")
            from .gallery_ui import BOX_TYPES

            if cfg.display.box_type not in BOX_TYPES:
                raise ValueError(f"display.box_type {cfg.display.box_type!r}: choose one of {BOX_TYPES}")
            if n == 2:
                self.layout = LAYOUTS[cfg.display.layout]
            else:
                print(f"[pipeline] display.layout {cfg.display.layout} needs two cameras; "
                      "showing one window per camera instead")
        # gallery layout: the pipeline draws / records the combined view, the cameras draw nothing themselves
        cam_cfg = replace(cfg, display=replace(cfg.display, show=False)) if self.layout else cfg
        self.cameras = [
            CameraStream(cam, cam_cfg, self.reid, None if self.layout else _save_path(cfg.display.save_path, cam, n),
                         gal)
            for cam, gal in zip(cfg.cameras, galleries)
        ]
        # gallery layout: drawn on its own thread (render ~20 ms on the Genio CPU) from the newest result per camera
        self._latest = {}  # CameraStream -> (image, FrameResult, frame time, frame number)
        self._ui_cond = threading.Condition()
        self._ui_seq = 0  # bumped on every new result
        self._ui_thread: threading.Thread | None = None
        self._ui_writer: VideoRecorder | None = None
        self._panel_cache: dict = {}
        self._ui_draws = 0  # frames drawn by the UI thread (UI fps in the stats line)
        self._ui_draw_s = 0.0  # time spent drawing them
        self._camera_ids = {}  # CameraStream -> camera_id (sent to the service, shown over the camera in the UI)
        self._video_start = {}  # CameraStream -> local start time of a video file (frame time = start + k / fps)
        self._clocks = {}  # CameraStream -> its own TickClock (all anchored at whole UTC seconds, so they agree)
        self.floorplan = None  # floorplan.FloorPlan (--floorplan): in the combined view's panel, else its own window
        use_floorplan = bool(cfg.display.floorplan)
        if use_floorplan and cfg.gallery.mode != "shared":
            print("[pipeline] --floorplan only works with --gallery shared: not shown")
            use_floorplan = False
        if use_floorplan and self.layout is None and not (cfg.display.show and cfg.display.sink == "opencv"):
            print("[pipeline] --floorplan needs the combined view (display.layout) or a desktop window: not shown")
            use_floorplan = False
        if use_service or self.layout is not None or use_floorplan:
            self._setup_camera_ids()
        if use_floorplan:
            from .floorplan import FloorPlan
            from .gallery_ui import gcolor
            from .visualizer import person_color

            lay = self.layout
            self.floorplan = FloorPlan(cfg.display.floorplan, list(self._camera_ids.values()),
                                       color=gcolor if lay is not None else person_color,  # as in the video
                                       size=(lay.w - lay.panel[0], lay.h - lay.panel[1]) if lay is not None else None)
            self._ui_panel = True  # the plan takes the gallery panel's place (also without the service)
        if use_service:
            self._setup_service()
        self._running = False

    def _setup_camera_ids(self) -> None:
        """camera_id from config, or from a video file's name (51_203_<date>_<start>_<end>.mp4) with its start time."""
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

    def _setup_service(self) -> None:
        from .gallery_service import GalleryServiceClient

        ids = list(self._camera_ids.values())
        if len(set(ids)) != len(ids):
            raise ValueError(f"camera_ids must be unique for the gallery service, got {ids}")
        self.service = GalleryServiceClient(self.cfg.gallery.service_url, ids, self.tz, TickClock(TICK_PERIOD),
                                            reset=self.cfg.gallery.service_reset, ui=self.layout is not None)
        for cam in self.cameras:
            cam.count_people = self.service.__len__

    def _frame_time(self, cam: CameraStream, packet: FramePacket) -> datetime:
        return self._time_at(cam, packet.frame_id, packet.timestamp)

    def _time_at(self, cam: CameraStream, frame_id: int, decoded_at: float) -> datetime:
        """Video file: start + frame index / fps (start from the file name, else from the first frame's wall clock).
        Live stream: wall clock at decode (decoded_at: time.monotonic())."""
        decoded = datetime.now(self.tz) - timedelta(seconds=time.monotonic() - decoded_at)
        if cam.source is None or not os.path.isfile(cam.cam.url):
            return decoded
        if cam not in self._video_start:
            self._video_start[cam] = decoded - timedelta(seconds=frame_id / (cam.source.fps or 15.0))
        return self._video_start[cam] + timedelta(seconds=frame_id / (cam.source.fps or 15.0))

    def _process(self, cam: CameraStream, packet: FramePacket, dets, detect_ms: float):
        if self.service is None:
            result = cam.process(packet, dets, detect_ms)
            ts = self._frame_time(cam, packet) if self.layout is not None or self.floorplan is not None else None
        else:
            cid = self._camera_ids[cam]
            ts = self._frame_time(cam, packet)
            n = self._clocks[cam].due(ts)
            result = cam.process(packet, dets, detect_ms, tick=n is not None)  # tick frames: embed every clean track
            if n is not None:
                self.service.add(cid, n, result, ts)  # records carry the local person_id; sent in the background
            result.person_ids = self.service.global_ids(cid, result)  # display / Cupola show the global IDs
        if self.floorplan is not None:
            self.floorplan.update(self._camera_ids[cam], result, ts)
        if self.layout is not None:
            with self._ui_cond:
                self._latest[cam] = (packet.image, result, ts, packet.frame_id)
                self._ui_seq += 1
                self._ui_cond.notify()
        return result

    # ---- gallery layout: both cameras (+ the shared gallery panel or the floor plan) in one window ----
    @property
    def UI_WINDOW(self) -> str:
        return "shared gallery" if self._ui_panel else "per-camera gallery"

    def _ui_loop(self) -> None:
        """UI thread: redraw whenever a camera has a new result; owns the window, waitKey and the UI recording."""
        try:
            if self.cfg.display.show:
                self._open_ui_window()
            if self.cfg.display.smooth:
                self._smooth_ui_loop()
                return
            seen = 0
            while self._running:
                with self._ui_cond:
                    self._ui_cond.wait_for(lambda: self._ui_seq != seen or not self._running, timeout=0.2)
                    if self._ui_seq == seen:
                        continue
                    seen = self._ui_seq
                    latest = dict(self._latest)
                if len(latest) < len(self.cameras):
                    continue  # wait until every camera has a frame
                self._draw_gallery_ui(latest)
                self._poll_keys()
        finally:
            if self._ui_writer is not None:
                self._ui_writer.close()
            if self._sink is not None:
                self._sink.close()

    def _poll_keys(self) -> None:
        """opencv window: q quits (the other sinks have no window to take keys; stop them with Ctrl+C)."""
        if self._sink is not None and self._sink.keys and cv2.waitKey(1) & 0xFF == ord("q"):
            self._running = False

    def _smooth_ui_loop(self) -> None:
        """display.smooth: redraw at the video's frame rate with every camera's newest decoded frame (also the ones
        that skipped detection), overlaid with that camera's newest result. The video plays smoothly; the boxes are
        those of the last processed frame, so they trail moving people by the processing latency. Sources without
        such frames (opencv / gstreamer backends) show the processed frame as before."""
        fps = max((cam.source.fps for cam in self.cameras if cam.source is not None and cam.source.fps), default=0.0)
        period = 1.0 / (fps or 30.0)
        seen, seen_result = {}, -1
        next_t = time.monotonic()
        while self._running:
            with self._ui_cond:
                latest = dict(self._latest)
                result_seq = self._ui_seq
            if len(latest) == len(self.cameras):  # every camera has a result
                view, changed = {}, result_seq != seen_result
                for cam in self.cameras:
                    image, result, ts, fid = latest[cam]
                    disp = cam.source.latest_display() if cam.source is not None else None
                    if disp is not None:
                        seq, image, fid, decoded_at = disp
                        ts = self._time_at(cam, fid, decoded_at)
                        changed |= seen.get(cam) != seq
                        seen[cam] = seq
                    view[cam] = (image, result, ts, fid)
                if changed:
                    seen_result = result_seq
                    t = time.perf_counter()
                    self._draw_gallery_ui(view)
                    self._ui_draw_s += time.perf_counter() - t
            self._poll_keys()
            next_t = max(next_t + period, time.monotonic() - period)  # never try to catch up more than one frame
            time.sleep(max(next_t - time.monotonic(), 0.0))

    def _draw_gallery_ui(self, latest: dict) -> None:
        from .gallery_ui import render

        frames, cam_ids, ts, boxes = [], [], [], {}
        for cam in self.cameras:
            image, result, t, _ = latest[cam]
            cid = self._camera_ids[cam]
            frames.append(image)
            cam_ids.append(cid)
            ts.append(t)
            # shared: the label comes from gid_of by track_id; per_camera: the camera's own person_id
            # (whichever tracker + this pipeline's Re-ID gallery). conf: YOLO score, drawn under the box
            # untracked detections too (tracked False): box_type separated draws every YOLO box
            boxes[cid] = [({"track_id": int(tid), "person_id": result.person_ids[i], "tracked": bool(tid >= 0),
                            "conf": float(result.detections.conf[i])}, result.detections.xyxy[i])
                          for i, tid in enumerate(result.track_ids)]
        first_frame = latest[self.cameras[0]][3]
        # fps = frames actually finished per second, latency = taking a frame -> its result ready (camera.py)
        perf = [f"fps {cam.fps:.1f}  latency {cam.latency_ms:.0f} ms" for cam in self.cameras]
        reuse = getattr(self, "_ui_canvas", None)
        plan = self.floorplan.panel() if self.floorplan is not None else None
        if self.service is not None:
            st = self.service.ui_state()
            gid_of = {(cid, tid): g for (cid, tid), g in st["gid"].items()}
            info = {"title": f"Shared gallery ({self.cfg.gallery.service_url})", "source": "pipeline",
                    "tick": st["tick"], "sent": st["sent"], "records": st["records"], "post_ms": st["post_ms"],
                    "frame": first_frame, "perf": perf}
            canvas = render(frames, cam_ids, boxes, gid_of, st["mapping"], st["stats"], info, st["events"], self.tz,
                            ts, self.layout, self._panel_cache, st["sent"],  # panel redrawn only after a new batch
                            box_type=self.cfg.display.box_type, out=reuse, plan=plan)
        else:
            canvas = render(frames, cam_ids, boxes, None, [], {}, {"frame": first_frame, "perf": perf}, [], self.tz, ts,
                            self.layout, panel=plan is not None, box_type=self.cfg.display.box_type, out=reuse,
                            plan=plan)
        # the display sinks copy the canvas, so it can be drawn into again next time; the recorder queues it
        self._ui_canvas = None if self.cfg.display.save_path else canvas
        if self.cfg.display.save_path:
            if self._ui_writer is None:
                p = Path(self.cfg.display.save_path)
                name = "shared_gallery.mp4" if self._ui_panel else "per_camera_gallery.mp4"
                path = str(p / name) if not p.suffix else str(p)
                fps = self.cameras[0].source.fps or 15.0
                h, w = canvas.shape[:2]
                self._ui_writer = VideoRecorder(path, fps, (w, h), "gallery-ui")
            self._ui_writer.write(canvas)
        if self._sink is not None:
            t = time.perf_counter()
            self._sink.show(canvas)
            self._ui_show_s += time.perf_counter() - t
        self._ui_draws += 1

    def _open_ui_window(self) -> None:
        from .display_sink import make_sink

        lay = self.layout
        # portrait: made for the 1200x1920 panel, fill it; landscape, as simulate.py: 3/4 of the canvas
        # (per_camera: only the camera column). kmssink / wayland are always full screen.
        w = lay.w if self._ui_panel else lay.panel[0]
        self._sink = make_sink(self.cfg.display.sink, self.UI_WINDOW, fullscreen=lay.h > lay.w,
                               size=(w * 3 // 4, lay.h * 3 // 4))

    def run(self) -> None:
        for cam in self.cameras:
            cam.start()
        if self._det_worker is not None:  # the main loop now gets packets that already carry their detections
            for cam in self.cameras:
                cam.source = DetectedSource(cam.source).start()
            self._det_worker.start([cam.source for cam in self.cameras])
        last_report = time.monotonic()
        last_draws, last_draw_s, last_show_s = 0, 0.0, 0.0
        self._running = True
        if self.layout is not None:
            self._ui_thread = threading.Thread(target=self._ui_loop, name="gallery-ui", daemon=True)
            self._ui_thread.start()
        try:
            while self._running:
                batch = [(cam, p) for cam in self.cameras if (p := cam.poll()) is not None]
                if not batch:
                    if all(cam.finished for cam in self.cameras):
                        break  # every video file has ended
                    time.sleep(IDLE_SLEEP_S)
                    continue

                if self.detector is None:  # detections came with the frames (source.backend nnstreamer)
                    dets_list = [packet.detections for _, packet in batch]
                    detect_ms = [packet.detect_ms for _, packet in batch]
                else:
                    t = time.perf_counter()
                    dets_list = self.detector.detect([packet.image for _, packet in batch])
                    detect_ms = [(time.perf_counter() - t) * 1000] * len(batch)  # one shared call for the batch

                for (cam, packet), dets, ms in zip(batch, dets_list, detect_ms):
                    cam.output(self._process(cam, packet, dets, ms))

                if self.layout is None and self.floorplan is not None:
                    self.floorplan.show()
                if self.layout is None and self.cfg.display.show and cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                now = time.monotonic()
                if now - last_report >= self.cfg.logging.stats_interval_s:
                    for cam in self.cameras:
                        if (line := cam.stats_line()) is not None:
                            print(line)
                    if self.service is not None:
                        print(self.service.stats_line())
                    if self._ui_thread is not None:
                        draws, draw_s, show_s = self._ui_draws, self._ui_draw_s, self._ui_show_s
                        k = max(draws - last_draws, 1)
                        ms = (draw_s - last_draw_s) / k * 1000
                        show_ms = (show_s - last_show_s) / k * 1000
                        print(f"[stats ui] {(draws - last_draws) / (now - last_report):.1f} fps drawn"
                              f"{f', draw {ms:.0f}ms (smooth)' if self.cfg.display.smooth else ''}"
                              f", of which show {show_ms:.0f}ms [{self.cfg.display.sink}]")
                        last_draws, last_draw_s, last_show_s = draws, draw_s, show_s
                    last_report = now
        finally:
            if self.service is not None:
                self.service.close()
            if self._det_worker is not None:
                self._det_worker.stop()
            for cam in self.cameras:
                cam.stop()
            if self._ui_thread is not None:
                self._running = False
                with self._ui_cond:
                    self._ui_cond.notify()
                self._ui_thread.join(timeout=10)  # closes the window and finishes the UI recording
            elif self.cfg.display.show:
                cv2.destroyAllWindows()

    def stop(self) -> None:
        self._running = False
