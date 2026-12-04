"""Track module: TrackTrack (CVPR 2025) or ByteTrack called directly, without model.track().

TRACKTRACK.update() and BYTETracker.update() takes detections exposing .xywh / .conf / .cls plus the BGR frame, and returns an (M, 8) array
[x1, y1, x2, y2, track_id, score, cls, idx], where idx is the input detection row the track matched this frame.
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

try:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track_tracker import TRACKTRACK
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
except ImportError:  # MediaTek Genio board: no torch / ultralytics -> NumPy ByteTrack port
    from .bytetrack_np import BYTETracker

    TRACKTRACK = None
    BYTETRACK_DEFAULTS = {"fuse_score": True}  # ultralytics/cfg/trackers/bytetrack.yaml knobs not in our config

from .config import TrackerConfig
from .types import Detections


class PersonTracker:
    def __init__(self, cfg: TrackerConfig, kind: str | None = None):
        """kind: tracktrack | bytetrack; None takes cfg.tracker_type (config.yaml tracker.tracker_type). Both read the
        same config knobs; anything not in the config (e.g. ByteTrack's fuse_score) keeps the library default from
        ultralytics/cfg/trackers/<kind>.yaml."""
        kind = kind or cfg.tracker_type
        if kind not in ("tracktrack", "bytetrack"):
            raise ValueError(f"unknown tracker: {kind}")
        if TRACKTRACK is None:
            if kind != "bytetrack":
                raise ValueError(f"tracker {kind!r} needs ultralytics; without it only bytetrack is available")
            args = dict(BYTETRACK_DEFAULTS)
        else:
            args = YAML.load(check_yaml(f"{kind}.yaml"))  # library defaults for every knob not in our config
        args.update(asdict(cfg))
        args["tracker_type"] = kind
        self._tracker = (TRACKTRACK if kind == "tracktrack" else BYTETracker)(SimpleNamespace(**args))
        self.last_tracks = np.zeros((0, 8), np.float32)  # raw TRACKTRACK output of the last update(), for drawing

    def update(self, dets: Detections, image: np.ndarray) -> np.ndarray:
        """Advance one frame. Returns (N,) track id per detection row, -1 if that detection is not tracked."""
        xyxy = dets.xyxy
        xywh = np.empty_like(xyxy)
        xywh[:, :2] = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        xywh[:, 2:] = xyxy[:, 2:] - xyxy[:, :2]

        out = self._tracker.update(_Dets(xywh, dets.conf, dets.cls), img=image)
        self.last_tracks = out.reshape(-1, 8)

        ids = np.full(len(dets), -1, dtype=int)
        for row in out:
            idx = int(row[7])
            if 0 <= idx < len(ids):
                ids[idx] = int(row[4])
        return ids


class _Dets(SimpleNamespace):
    """Detections as the ultralytics trackers read them; ByteTrack also indexes them with a boolean mask."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        super().__init__(xywh=xywh, conf=conf, cls=cls)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, i) -> "_Dets":
        return _Dets(self.xywh[i], self.conf[i], self.cls[i])
