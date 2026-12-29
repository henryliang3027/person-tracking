"""Typed configuration loaded from config.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

try:
    from ultralytics.utils import YAML  # bundled YAML loader, avoids an extra PyYAML dependency
except ImportError:  # edge board without torch / ultralytics: plain PyYAML
    import yaml as _yaml

    class YAML:
        @staticmethod
        def load(path):
            with open(path, encoding="utf-8") as f:
                return _yaml.safe_load(f)


REPO_ROOT = Path(__file__).resolve().parents[1]


def default_config_path() -> str:
    """config.yaml in the repo root if this machine has one (not tracked by git: a local copy / override;
    scripts/deploy_genio.sh puts the Genio one there), else configs/amd.yaml."""
    local = REPO_ROOT / "config.yaml"
    return str(local if local.is_file() else REPO_ROOT / "configs" / "amd.yaml")


@dataclass
class CameraConfig:
    name: str  # used in window titles, log lines and per-camera recording file names
    url: str  # RTSP URL or local video file
    cupola_camera_url: str = ""  # Cupola camera uri / relayUri / path to draw on; empty = no Cupola push
    camera_id: str = ""  # camera id in track updates (e.g. "51_203"); empty = use `name`


@dataclass
class SourceConfig:
    """Decoding options shared by every camera; `url` is filled in per camera."""

    url: str = ""
    backend: str = "opencv"
    transport: str = "tcp"
    reconnect_delay_s: float = 2.0
    gst_decode: str = "rtph264depay ! h264parse ! avdec_h264"
    # [w, h]: working resolution, frames are scaled to it right after decoding (every backend and record.py), so
    # detection, Re-ID crops and display all use it; empty = native size
    gst_size: list = field(default_factory=list)
    gst_convert_threads: int = 1  # videoconvert n-threads (BGR conversion of large frames is CPU heavy)
    # gstreamer / nnstreamer, rtsp:// H.264 only: decode on the MediaTek VDEC (v4l2h264dec) and scale / convert to BGR
    # on the MDP (v4l2convert) instead of avdec_h264 + videoscale + videoconvert on the CPU (Genio 720, one 3840x1920
    # 30 fps camera: ~60% of a core instead of ~200%). Files keep decodebin (the VDEC's MPEG-4 limit is 2048x1088).
    hw_decode: bool = False


@dataclass
class DetectorConfig:
    weights: str = "yolo26s.pt"
    imgsz: int | list = 1920  # nnstreamer: the .dla input, int (square) or [w, h]
    conf: float = 0.1
    iou: float = 0.7  # NMS IoU; used by the .dla decode (source.backend nnstreamer), Ultralytics uses its own 0.7
    # nnstreamer: input tensor type of the .dla. float32 = pixels / 255 (fp32 .dla) | uint8 = raw pixels (INT8 .dla
    # compiled with a uint8 input, scale 1/255)
    input_dtype: str = "float32"
    # nvtnpu (Novatek NT98800): also drop a box that lies more than `contain` inside a higher-scored one (0 = off);
    # box = ltrb (raw l,t,r,b output decoded on the CPU) | decoded | auto (ltrb if the file name contains "ltrb")
    contain: float = 0.0
    box: str = "auto"
    device: Any = 0
    half: bool = True
    # Ultralytics backends: off = YOLO in the main loop (detect, track, Re-ID one after the other) | per_camera = one
    # YOLO thread and model per camera, one frame per inference | batch = one YOLO thread, every camera's newest frame
    # in one batch. per_camera / batch overlap detection with tracking / Re-ID (detect_worker.py)
    worker: str = "off"


@dataclass
class TrackerConfig:
    tracker_type: str = "tracktrack"  # tracktrack | bytetrack
    track_high_thresh: float = 0.4
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.5
    match_thresh: float = 0.8
    track_buffer: int = 30
    gmc_method: str = "none"


@dataclass
class ReIDConfig:
    model: str = ""
    providers: list = field(default_factory=lambda: ["CPUExecutionProvider"])
    input_size: list = field(default_factory=lambda: [128, 256])
    mean: list = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list = field(default_factory=lambda: [0.226, 0.226, 0.226])
    min_box_height: int = 48
    min_conf: float = 0.5
    max_overlap_iou: float = 0.3
    update_interval: int = 5


@dataclass
class GalleryConfig:
    mode: str = "per_camera"  # per_camera: IDs numbered per camera | shared: one gallery, same person = same ID
    max_embeddings_per_person: int = 20
    match_threshold: float = 0.65
    cross_camera_threshold: float = 0.80  # shared mode: to a person not seen on this camera yet
    match_metric: str = "max"
    track_timeout_s: float = 5.0
    identity_ttl_s: float = 600.0
    # shared mode: URL of a shared-gallery HTTP service (reid-heatmap `multi-cam serve`) that hands out the global
    # IDs; empty = the in-process shared gallery (match_threshold / cross_camera_threshold)
    service_url: str = ""
    service_reset: bool = True  # POST /reset at start (track and person IDs restart at 1 with this program)


@dataclass
class DisplayConfig:
    show: bool = True
    window_size: list = field(default_factory=lambda: [1440, 720])
    draw_detections: bool = True
    save_path: str | None = None
    # cameras: one window per camera | portrait (1200x1920) / landscape (1920x1080): both cameras in one window, as
    # shared_gallery/simulate.py draws it, plus the shared gallery's table + assignments with --gallery shared and
    # gallery.service_url (two cameras)
    layout: str = "cameras"
    # portrait / landscape layout: combined = one box per track in its ID's color (ID above, YOLO confidence below) |
    # separated = red track box + red ID tag, green YOLO detection box + green confidence tag
    box_type: str = "combined"
    # portrait / landscape layout: redraw at the video's frame rate with every decoded frame and the newest boxes
    # (boxes trail by the processing latency), instead of only the processed frames (choppy when processing is slower
    # than the stream). Needs a source that hands out every frame: source.backend nnstreamer (Genio); others ignore it
    smooth: bool = True
    # where the view goes: opencv = cv2.imshow window | kmssink = full screen straight to HDMI (NT98800; the weston
    # desktop is stopped meanwhile and restarted after) | wayland = full-screen waylandsink on the weston desktop.
    # kmssink / wayland show the combined view (portrait / landscape layout) of two cameras; see display_sink.py
    sink: str = "opencv"
    # floor-plan calibration file (configs/floorplan.yaml): everybody's position on the 2D plan, in place of
    # the gallery table + assignments (layout cameras: in a window of its own); empty = off. Needs gallery.mode shared
    floorplan: str = ""


@dataclass
class CupolaConfig:
    enabled: bool = False
    server: str = ""
    resolution: str = "auto"
    send_interval_s: float = 0.2
    box_ttl_ms: int = 1000


@dataclass
class RecordConfig:
    """Record mode (record.py): track-update export from video files."""

    timezone: str = "Asia/Taipei"  # video file names are local start times; output times carry this offset


@dataclass
class LoggingConfig:
    stats_interval_s: float = 5.0


@dataclass
class PipelineConfig:
    cameras: list[CameraConfig]
    source: SourceConfig
    detector: DetectorConfig
    tracker: TrackerConfig
    reid: ReIDConfig
    gallery: GalleryConfig
    display: DisplayConfig
    cupola: CupolaConfig
    logging: LoggingConfig
    record: RecordConfig


def _build(cls, data: dict | None):
    """Create a dataclass from a dict, rejecting unknown keys so typos in config.yaml fail loudly."""
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys in config: {sorted(unknown)}")
    return cls(**data)


def _resolve(path: str | None, base: Path) -> str | None:
    """Resolve a path relative to the config file's folder (absolute paths and URLs are kept)."""
    if not path or "://" in path:
        return path
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else (base / p).resolve())


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path).resolve()
    raw = YAML.load(path) or {}
    base = path.parent
    cameras = [_build(CameraConfig, c) for c in raw.get("cameras") or []]
    if not cameras:
        raise ValueError("config needs at least one entry under `cameras`")
    names = [c.name for c in cameras]
    if len(set(names)) != len(names):
        raise ValueError(f"camera names must be unique, got {names}")
    for cam in cameras:
        cam.url = _resolve(cam.url, base)  # URLs are kept as is, file paths become absolute
    cfg = PipelineConfig(
        cameras=cameras,
        source=_build(SourceConfig, raw.get("source")),
        detector=_build(DetectorConfig, raw.get("detector")),
        tracker=_build(TrackerConfig, raw.get("tracker")),
        reid=_build(ReIDConfig, raw.get("reid")),
        gallery=_build(GalleryConfig, raw.get("gallery")),
        display=_build(DisplayConfig, raw.get("display")),
        cupola=_build(CupolaConfig, raw.get("cupola")),
        logging=_build(LoggingConfig, raw.get("logging")),
        record=_build(RecordConfig, raw.get("record")),
    )
    cfg.detector.weights = _resolve(cfg.detector.weights, base)
    cfg.reid.model = _resolve(cfg.reid.model, base)
    cfg.display.floorplan = _resolve(cfg.display.floorplan, base) or ""
    if cfg.display.save_path:
        cfg.display.save_path = _resolve(cfg.display.save_path, base)
    return cfg
