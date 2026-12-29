"""Floor-plan view (main.py --floorplan): where the tracked people of both cameras stand on the 2D plan.

Drawn in the panel next to (landscape) or below (portrait) the two videos, in place of the shared gallery's table and
assignment log; only with display.layout cameras (no combined view) it gets a window of its own.

Each camera is an upright 360-degree (equirectangular) camera with a known plan position, height, yaw and small tilt
(configs/floorplan.yaml), so an image point gives a direction in the room. A person's position comes from, in this order:

    feet      the bottom of the box lies on visible floor (hand-drawn polygons per camera): direction -> floor point.
              Seen by both cameras: the two points are averaged, the nearer camera counts more.
    crossing  feet hidden, but both cameras see the person: where the two horizontal directions cross. Not used when
              the directions are nearly parallel (person near the line between the cameras).
    direction feet hidden and one camera only: a dashed line, no position.

Only with --gallery shared: combining two cameras needs IDs that are the same on both. Only cv2 / numpy, drawn in the thread that owns the other windows.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import YAML
from .gallery_ui import gcolor, text

FULL_W, FULL_H = 3840, 1920  # the floor polygons are in pixels of the full-size frame
FOOT_OFFSET_M = 0.15  # the box ends at the toes nearest to the camera, the body is about half a shoe further away
FEET_MARGIN_PX = 4  # look this far below the box (full-size pixels) for visible floor
MIN_CROSSING_DEG = 20.0  # directions closer to parallel than this give no usable crossing
CONFLICT_M = 1.0  # one ID, feet seen by both cameras this far apart: most likely two people, do not average
SYNC_S = 0.2  # only combine the cameras' results when their frame times are this close
PERIOD_S = 0.1  # redraw at most this often
TRAIL_S = 3.0
SMOOTH = 0.5  # weight of the new position (1 = no smoothing)
PX_PER_M = 60.0  # own window; in the panel the plan is scaled to fit
LEGEND_H = 56  # rows below the plan: legend + the date warning
BG, INK, DIM, RED = (247, 250, 250), (40, 40, 40), (120, 120, 120), (40, 40, 210)


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Camera -> plan, Rz(yaw) Ry(pitch) Rx(roll), degrees."""
    (cy, sy), (cp, sp), (cr, sr) = ((np.cos(a), np.sin(a)) for a in np.radians([yaw, pitch, roll]))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


class PlanCamera:
    """One calibrated camera: image point (full-size pixels) -> direction / floor point on the plan."""

    def __init__(self, cfg: dict):
        self.xy = np.array([cfg["x"], cfg["y"]], float)
        self.h = float(cfg["h"])
        self.rot = _rotation(cfg["yaw"], cfg.get("pitch", 0.0), cfg.get("roll", 0.0))
        self.floor = np.zeros((FULL_H, FULL_W), np.uint8)
        for poly in cfg["floor"]:
            cv2.fillPoly(self.floor, [np.array(poly, np.int32)], 1)

    def ray(self, u: float, v: float) -> np.ndarray:
        az, el = np.radians(u / FULL_W * 360 - 180), np.radians(90 - v / FULL_H * 180)
        return self.rot @ np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    def bearing(self, box) -> np.ndarray:
        d = self.ray((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)[:2]
        return d / np.hypot(*d)

    def feet(self, box) -> np.ndarray | None:
        """Floor position of the person, or None when the feet are not visible."""
        u, w, v = (box[0] + box[2]) / 2, box[2] - box[0], int(np.clip(box[3] + FEET_MARGIN_PX, 0, FULL_H - 1))
        if sum(self.floor[v, int(u + k * w) % FULL_W] for k in (-0.2, 0.0, 0.2)) < 2:
            return None
        r = self.ray(u, box[3])
        if r[2] > -0.05:  # (almost) horizontal: no floor point
            return None
        return self.xy + r[:2] * self.h / -r[2] + r[:2] / np.hypot(*r[:2]) * FOOT_OFFSET_M


def crossing(a: PlanCamera, da: np.ndarray, b: PlanCamera, db: np.ndarray) -> np.ndarray | None:
    s = da[0] * db[1] - da[1] * db[0]
    if abs(s) < np.sin(np.radians(MIN_CROSSING_DEG)):
        return None
    d = b.xy - a.xy
    ta, tb = (d[0] * db[1] - d[1] * db[0]) / s, (d[0] * da[1] - d[1] * da[0]) / s
    return a.xy + da * ta if ta > 0.3 and tb > 0.3 else None


class FloorPlan:
    """Keeps every camera's newest result and draws the plan. update() may run in another thread than show()."""

    WINDOW = "floor plan"

    def __init__(self, path: str, camera_ids: list[str], color=gcolor, size: tuple[int, int] | None = None):
        """size: (w, h) of the image to draw, the plan fitted into it and centred; None = PX_PER_M, for the window."""
        cfg = YAML.load(path)
        self.color = color
        self.cams = {c: PlanCamera(cfg["cameras"][c]) for c in camera_ids if c in cfg["cameras"]}
        if not self.cams:
            raise ValueError(f"--floorplan: none of the cameras {camera_ids} is in {path} ({list(cfg['cameras'])}); "
                             "set cameras[].camera_id or use a video named <camera_id>_<date>_<start>_<end>.mp4")
        for c in camera_ids:
            if c not in self.cams:
                print(f"[floorplan] camera {c} is not in {path}: its people are not on the plan")
        self.dates = [str(d) for d in cfg.get("valid_dates", [])]
        self.outline = np.array(cfg["outline"], float)
        x0, y0, x1, y1 = cfg["view"]
        self.origin = np.array([x0, y0], float)
        self._scale(x1 - x0, y1 - y0, size)
        self.base = self._background(Path(path).parent / cfg["image"], cfg["image_px_per_m"], x0, y0, x1, y1)
        self._latest: dict[str, tuple] = {}  # camera id -> (frame time, [(person id, box)])
        self._trail: dict = {}  # person key -> [(frame time in s, position)]
        self._checked_date = False
        self.note = ""
        self._next = 0.0
        self._opened = self._closed = False
        self._panel: np.ndarray | None = None

    def _scale(self, w_m: float, h_m: float, size: tuple[int, int] | None) -> None:
        """Pixels per metre, and where the plan (pw x ph, legend below it) sits in the image (w x h)."""
        self.k = PX_PER_M if size is None else min(size[0] / w_m, (size[1] - LEGEND_H) / h_m)
        self.pw, self.ph = int(w_m * self.k + 1e-6), int(h_m * self.k + 1e-6)
        self.w, self.h = size or (self.pw, self.ph + LEGEND_H)
        self.ox, self.oy = (self.w - self.pw) // 2, (self.h - LEGEND_H - self.ph) // 2

    def _background(self, path: Path, k: float, x0, y0, x1, y1) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"--floorplan: cannot read the plan image {path}")
        img = img[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)]
        base = np.full((self.h, self.w, 3), BG, np.uint8)
        base[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw] = cv2.resize(img, (self.pw, self.ph),
                                                                                interpolation=cv2.INTER_AREA)
        y = self.oy + self.ph + 24
        cv2.circle(base, (18, y - 5), 7, DIM, -1, cv2.LINE_AA)
        text(base, "feet visible", 32, y, 0.5, INK)
        cv2.circle(base, (158, y - 5), 7, DIM, 3, cv2.LINE_AA)
        text(base, "crossing of both cameras' directions", 172, y, 0.5, INK)
        for x in (488, 500, 512):
            cv2.line(base, (x, y - 5), (x + 7, y - 5), DIM, 2)
        text(base, "direction only (feet hidden)", 528, y, 0.5, INK)
        return base

    # ---- positions ----
    def update(self, camera_id: str, result, ts: datetime) -> None:
        """Newest result of one camera (pipeline thread)."""
        if camera_id not in self.cams:
            return
        h, w = result.packet.image.shape[:2]
        scale = np.array([FULL_W / w, FULL_H / h] * 2)
        people = [(result.person_ids[i], result.detections.xyxy[i] * scale)
                  for i, tid in enumerate(result.track_ids) if tid >= 0]
        self._latest[camera_id] = (ts, people)

    def locate(self) -> tuple[list[dict], float]:
        """Everybody in the newest results: [{key, label, color, how, pos, feet, bearing, gap}], newest frame time."""
        latest = dict(self._latest)
        if not latest:
            return [], 0.0
        newest = max(ts for ts, _ in latest.values())
        groups: dict = {}
        for cid, (ts, people) in latest.items():
            if (newest - ts).total_seconds() > SYNC_S:
                continue  # this camera is behind (or has stopped): its boxes belong to another moment
            for i, (pid, box) in enumerate(people):
                key = ("?", cid, i) if pid is None else pid  # pid: global ID
                old = groups.setdefault(key, {}).get(cid)
                # one ID twice in a camera (upper-body box inside a full-body box): keep the larger box
                if old is None or np.prod(box[2:] - box[:2]) > np.prod(old[2:] - old[:2]):
                    groups[key][cid] = box
        out = []
        for key, boxes in groups.items():
            unknown = isinstance(key, tuple)
            p = {"key": key, "color": DIM if unknown else self.color(key), "gap": None, "pos": None,
                 "label": "?" if unknown else f"G{key:03d}",
                 "bearing": {c: self.cams[c].bearing(b) for c, b in boxes.items()},
                 "feet": {c: f for c, b in boxes.items() if (f := self.cams[c].feet(b)) is not None}}
            feet = list(p["feet"].items())
            if len(feet) == 2 and (gap := float(np.hypot(*(feet[0][1] - feet[1][1])))) > CONFLICT_M:
                p["how"], p["gap"] = "conflict", gap
            elif feet:
                w = np.array([1 / max(np.hypot(*(f - self.cams[c].xy)), 0.5) ** 2 for c, f in feet])
                p["pos"], p["how"] = sum(wi * f for wi, (_, f) in zip(w, feet)) / w.sum(), "feet"
                p["gap"] = gap if len(feet) == 2 else None
            else:
                if len(boxes) == 2:
                    (a, da), (b, db) = p["bearing"].items()
                    x = crossing(self.cams[a], da, self.cams[b], db)
                    if x is not None and cv2.pointPolygonTest(self.outline.astype(np.float32), tuple(map(float, x)),
                                                              True) > -0.5:
                        p["pos"] = x
                p["how"] = "crossing" if p["pos"] is not None else "direction"
            out.append(p)
        return out, newest.timestamp()

    # ---- drawing ----
    def _px(self, p) -> tuple[int, int]:
        x, y = (np.asarray(p) - self.origin) * self.k
        return int(round(x)), int(round(y))

    def _wall(self, o: np.ndarray, d: np.ndarray) -> float:
        """Distance from o along d to the room's outline."""
        a, e = self.outline, np.roll(self.outline, -1, axis=0) - self.outline
        s = d[0] * e[:, 1] - d[1] * e[:, 0]
        w = a - o
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / s
            q = (w[:, 0] * d[1] - w[:, 1] * d[0]) / s
        hit = t[(np.abs(s) > 1e-9) & (t > 0.2) & (q >= 0) & (q <= 1)]
        return float(hit.min()) if len(hit) else 10.0

    def draw(self) -> np.ndarray:
        people, now = self.locate()
        img = self.base.copy()
        plan = img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw]
        for p in people:
            if p["pos"] is None or p["label"] == "?":
                continue
            tr = self._trail.setdefault(p["key"], [])
            if tr and 0 <= now - tr[-1][0] < 1.0 and np.hypot(*(p["pos"] - tr[-1][1])) < 1.0:
                p["pos"] = SMOOTH * p["pos"] + (1 - SMOOTH) * tr[-1][1]
            tr.append((now, p["pos"]))
        colors = {p["key"]: p["color"] for p in people}
        for key in list(self._trail):
            tr = self._trail[key] = [t for t in self._trail[key] if 0 <= now - t[0] <= TRAIL_S]
            if not tr:
                del self._trail[key]
                continue
            for (t0, a), (t1, b) in zip(tr, tr[1:]):
                if t1 - t0 < 0.5 and np.hypot(*(a - b)) < 1.0:
                    cv2.line(plan, self._px(a), self._px(b), colors.get(key, DIM), 2, cv2.LINE_AA)
        for p in sorted(people, key=lambda p: p["label"]):
            col = p["color"]
            if p["how"] == "direction":
                for c, d in p["bearing"].items():
                    o = self.cams[c].xy
                    far = self._wall(o, d)
                    for s in np.arange(0.4, far, 0.3):
                        cv2.line(plan, self._px(o + d * s), self._px(o + d * min(s + 0.12, far)), col, 2, cv2.LINE_AA)
                    text(plan, p["label"], *self._px(o + d * far * 0.6), 0.45, INK)
            elif p["how"] == "conflict":
                a, b = p["feet"].values()
                cv2.line(plan, self._px(a), self._px(b), RED, 1, cv2.LINE_AA)
                for q in (a, b):
                    self._dot(plan, q, col, p["label"])
            else:
                self._dot(plan, p["pos"], col, p["label"], hollow=p["how"] == "crossing")
        if self.note:
            text(img, self.note, 12, self.oy + self.ph + 48, 0.45, RED)
        return img

    def _dot(self, img, pos, col, label, hollow=False) -> None:
        x, y = self._px(pos)
        if hollow:
            cv2.circle(img, (x, y), 8, col, 3, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 9, col, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 10, INK, 1, cv2.LINE_AA)
        text(img, label, x + 13, y - 6, 0.5, (255, 255, 255), 4)
        text(img, label, x + 13, y - 6, 0.5, INK, 1)

    def _check_date(self) -> None:
        if self._checked_date or not self._latest:
            return
        self._checked_date = True
        day = f"{next(iter(self._latest.values()))[0]:%Y-%m-%d}"
        if self.dates and day not in self.dates:
            self.note = f"calibrated for {', '.join(self.dates)}, not checked for {day}: positions may be off"
            print(f"[floorplan] {self.note}")

    # ---- panel of the combined view (UI thread only) ----
    def panel(self) -> np.ndarray:
        """The current plan, redrawn at most every PERIOD_S."""
        now = time.monotonic()
        if self._panel is None or now >= self._next:
            self._next = now + PERIOD_S
            self._check_date()
            self._panel = self.draw()
        return self._panel

    # ---- own window (display.layout cameras; the thread that owns the other windows) ----
    def show(self) -> None:
        """Redraw the window, at most every PERIOD_S. Closing it stops the plan only, not the program."""
        now = time.monotonic()
        if self._closed or now < self._next or not self._latest:
            return
        self._next = now + PERIOD_S
        self._check_date()
        if self._opened and cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            self._closed = True
            return
        img = self.draw()
        if not self._opened:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WINDOW, img.shape[1], img.shape[0])
        cv2.imshow(self.WINDOW, img)
        self._opened = True
