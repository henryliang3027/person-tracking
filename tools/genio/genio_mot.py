"""Measure tracking on the MediaTek Genio board: MOT files for one video, every frame, for IDF1.

    python3 genio_mot.py --source 51_203_20261123_124935_125035.mp4 --out-dir mot/

Same per-camera path as main.py with source.backend nnstreamer and --gallery per_camera:
GStreamer decode -> source.gst_size -> BGRx, tee'd into (a) 640x640 RGB -> detector.weights (.dla) on the NPU,
decoded by genio.decode_person, and (b) the frame itself; then CameraStream.process (tracker, Re-ID on the APU,
a per-camera IdentityGallery). Differences from main.py, so the files can be scored against gt.txt:
  - no real-time playback and no leaky queues: every frame is detected, tracked and identified, in order;
  - the gallery clock is the video time (frame / fps), not the wall clock;
  - boxes are written in the source video's pixels (e.g. 3840x1920), frames count from 1 (MOTChallenge).
Writes <out-dir>/<video>_track.txt (tracker IDs) and <video>_person.txt (gallery person IDs, what the screen shows).
Score with ../groundtruth/eval_idf1.py --gt <gt.txt> --pred <file>.
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from person_pipeline.camera import CameraStream  # noqa: E402
from person_pipeline.capture import gst_parse_launch
from person_pipeline.config import CameraConfig, load_config
from person_pipeline.backends.genio import HEADS, MODEL_INPUT, NUM_CLASSES, REG_MAX, decode_person
from person_pipeline.reid import ReIDExtractor
from person_pipeline.types import FramePacket


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "config.yaml"))
    p.add_argument("--source", required=True, help="video file")
    p.add_argument("--out-dir", default=".", help="folder for the two MOT files")
    return p.parse_args()


def video_info(path: str) -> tuple[int, int, float]:
    import cv2

    cap = cv2.VideoCapture(path)
    info = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return info


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = replace(cfg, gallery=replace(cfg.gallery, mode="per_camera"),
                  display=replace(cfg.display, show=False), cupola=replace(cfg.cupola, enabled=False))
    det_cfg, src_cfg = cfg.detector, cfg.source
    src_w, src_h, fps = video_info(args.source)
    gw, gh = src_cfg.gst_size or (src_w, src_h)
    out_spec = ",".join(f"{g}:{g}:{4 * REG_MAX + NUM_CLASSES}:1" for g, _ in HEADS)
    desc = (
        f'filesrc location="{args.source}" ! decodebin ! videoscale ! video/x-raw,width={gw},height={gh} ! '
        f"videoconvert n-threads={src_cfg.gst_convert_threads} ! video/x-raw,format=BGRx ! tee name=t "
        f"t. ! queue max-size-buffers=4 ! videoconvert ! videoscale ! "
        f"video/x-raw,width={MODEL_INPUT},height={MODEL_INPUT},format=RGB ! tensor_converter ! "
        f"tensor_transform mode=transpose option=1:2:0:3 ! "
        f"tensor_transform mode=arithmetic option=typecast:float32,div:255.0 ! "
        f"tensor_filter framework=neuronsdk model={det_cfg.weights} inputtype=float32 "
        f"input={MODEL_INPUT}:{MODEL_INPUT}:3:1 outputtype=float32,float32,float32 output={out_spec} ! "
        f"tensor_sink name=res_sink sync=false "
        f"t. ! queue max-size-buffers=4 ! appsink name=frame_sink sync=false max-buffers=4 drop=false"
    )
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    stem = Path(args.source).stem
    cam = CameraConfig(name=stem, url=args.source, camera_id=stem)
    stream = CameraStream(cam, cfg, ReIDExtractor(cfg.reid), None)
    lock = threading.Lock()
    dets_by_pts: dict = {}

    def on_heads(sink, buffer):  # NPU result -> person boxes in gst_size pixels, keyed by the frame's PTS
        heads = []
        for i in range(buffer.n_memory()):
            mem = buffer.peek_memory(i)
            ok, info = mem.map(Gst.MapFlags.READ)
            if ok:
                try:
                    heads.append(np.frombuffer(info.data, np.float32).copy())
                finally:
                    mem.unmap(info)
        d = decode_person(heads, det_cfg.conf, det_cfg.iou, gw / MODEL_INPUT, gh / MODEL_INPUT)
        with lock:
            dets_by_pts[buffer.pts] = d

    pipeline = gst_parse_launch(desc)
    pipeline.get_by_name("res_sink").connect("new-data", on_heads)
    frame_sink = pipeline.get_by_name("frame_sink")
    pipeline.set_state(Gst.State.PLAYING)
    bus = pipeline.get_bus()
    scale = np.array([src_w / gw, src_h / gh, src_w / gw, src_h / gh], np.float32)
    track_rows, person_rows = [], []
    n, t0 = 0, time.monotonic()
    while True:
        sample = frame_sink.emit("try-pull-sample", 2 * Gst.SECOND)
        if sample is None:
            msg = bus.pop_filtered(Gst.MessageType.ERROR)
            if msg is not None:
                err, dbg = msg.parse_error()
                raise SystemExit(f"gstreamer error: {err} ({dbg})")
            if frame_sink.get_property("eos"):
                break
            continue
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        try:
            stride = info.size // gh
            image = np.frombuffer(info.data, np.uint8).reshape(gh, stride)[:, : gw * 4].reshape(gh, gw, 4)[:, :, :3].copy()
        finally:
            buf.unmap(info)
        while True:  # the NPU branch may still be busy with this frame
            with lock:
                dets = dets_by_pts.pop(buf.pts, None)
            if dets is not None:
                break
            time.sleep(0.001)
        n += 1
        packet = FramePacket(image=image, frame_id=n - 1, timestamp=time.monotonic(), detections=dets)
        result = stream.process(packet, dets, 0.0, now=(n - 1) / (fps or 15.0))
        boxes = result.detections.xyxy * scale
        for (x1, y1, x2, y2), c, tid, pid in zip(boxes, result.detections.conf, result.track_ids, result.person_ids):
            if tid < 0:
                continue
            line = f",{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.3f},-1,-1,-1"
            track_rows.append(f"{n},{int(tid)}{line}")
            if pid is not None:
                person_rows.append(f"{n},{int(pid)}{line}")
        if n % 150 == 0:
            print(f"[genio_mot] {n} frames, {n / (time.monotonic() - t0):.1f} fps, people {len(stream.gallery)}")
    pipeline.set_state(Gst.State.NULL)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}_track.txt").write_text("\n".join(track_rows) + "\n")
    (out / f"{stem}_person.txt").write_text("\n".join(person_rows) + "\n")
    print(f"[genio_mot] {n} frames in {time.monotonic() - t0:.0f}s, {len(stream.gallery)} people in the gallery, "
          f"{src_w}x{src_h} via {gw}x{gh} -> {out}/{stem}_track.txt, {stem}_person.txt")


if __name__ == "__main__":
    main()
