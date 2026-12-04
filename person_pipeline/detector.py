"""Person detection module: Ultralytics YOLO restricted to the COCO 'person' class."""

from __future__ import annotations

import numpy as np

from .config import DetectorConfig
from .types import Detections

PERSON_CLASS_NAME = "person"


class PersonDetector:
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        from ultralytics import YOLO  # imported here so the Genio board (no torch) can load this package

        self.model = YOLO(cfg.weights)
        # COCO models have person = 0, but custom ones differ (e.g. CrowdHuman head/person has head = 0, person = 1)
        ids = [i for i, n in self.model.names.items() if n == PERSON_CLASS_NAME]
        if not ids:
            raise ValueError(f"{cfg.weights}: no '{PERSON_CLASS_NAME}' class in {self.model.names}")
        self.person_class_id = ids[0]
        self.half = bool(cfg.half) and str(cfg.device) != "cpu"

    def warmup(self, batch: int = 1, shape=(1920, 3840, 3)) -> None:
        """First inference builds GPU kernels and is slow; do it before the stream starts, at the real batch size."""
        self.detect([np.zeros(shape, np.uint8)] * batch)

    def detect(self, images: list[np.ndarray]) -> list[Detections]:
        """Run one batched inference over several frames (one per camera). Returns one Detections per image."""
        results = self.model.predict(
            images,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=[self.person_class_id],
            device=self.cfg.device,
            quantize=16 if self.half else 32,  # replaces the deprecated half=True
            verbose=False,
        )
        return [self._to_detections(r) for r in results]

    @staticmethod
    def _to_detections(result) -> Detections:
        boxes = result.boxes.cpu().numpy()
        if len(boxes) == 0:
            return Detections.empty()
        return Detections(
            xyxy=boxes.xyxy.astype(np.float32),
            conf=boxes.conf.astype(np.float32),
            cls=boxes.cls.astype(np.float32),
        )
