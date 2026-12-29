"""Shared-gallery UI: two camera videos + the shared gallery's mapping table and latest assignments in one canvas.

Used by shared_gallery/simulate.py and by main.py --gallery shared --layout portrait|landscape (e.g. on the
MediaTek Genio 720's 1200x1920 portrait panel). Only cv2 / numpy / stdlib, so it also runs on the board.

    landscape 1920x1080: cameras on the left (camera 1 above camera 2), gallery panel on the right
    portrait  1200x1920: camera 1, camera 2, gallery panel, stacked top to bottom
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, tzinfo

import cv2
import numpy as np

HEAD_H = 40  # camera title bar above each video


@dataclass(frozen=True)
class Layout:
    """Canvas geometry. The gallery panel's y values are offsets from the panel's top edge (py)."""

    w: int
    h: int
    vid_w: int
    vid_h: int
    cam_gap: int  # empty rows between the two camera blocks
    panel: tuple  # x0, y0 of the gallery panel (it runs to the canvas' right / bottom edge)
    rows_end: int  # table rows stop above this offset
    legend_y: int
    events_y: int  # "Assignments" heading
    event_h: int
    max_events: int
    cols: tuple = (20, 230, 430, 630, 710)  # x of: global id, camera 1, camera 2, bank, last seen
    max_chars: int = 22  # a camera's track/person list is cut to this many characters


LAYOUTS = {
    # 1920x1080: cameras on the left, gallery panel on the right
    "landscape": Layout(1920, 1080, 960, 480, 20, (960, 0), 820, 830, 870, 24, 7),
    # 1200x1920 (Genio 720 DSI panel): camera 1, camera 2, gallery panel stacked
    "portrait": Layout(1200, 1920, 1200, 600, 0, (0, 1280), 430, 450, 485, 22, 6,
                       cols=(20, 200, 520, 870, 980), max_chars=30),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, DIM, BG, PANEL = (255, 255, 255), (150, 150, 150), (110, 110, 110), (24, 24, 24), (38, 38, 38)
CROSS_BG = (40, 70, 40)
TRACK_RED, DETECT_GREEN = (0, 0, 255), (0, 200, 0)  # box_type separated
BOX_TYPES = ("combined", "separated")


def gcolor(g: int | None) -> tuple:
    if g is None:
        return GRAY
    rng = np.random.default_rng(g * 7919 + 3)
    return tuple(int(c) for c in rng.integers(90, 256, 3))


def text(img, s, x, y, scale=0.55, col=WHITE, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, col, thick, cv2.LINE_AA)


def unit_key(r: dict):
    """What the service keys a record / mapping row by: track_id when present, else person_id."""
    return r["track_id"] if "track_id" in r else r["person_id"]


def unit_label(r: dict) -> str:
    if "track_id" not in r:
        return f"P{r['person_id']}"
    return f"T{r['track_id']}/P{r['person_id'] if r.get('person_id') is not None else '?'}"


def hms(iso: str | None, tz: tzinfo) -> str:
    if not iso:
        return "-"
    t = datetime.fromisoformat(iso).astimezone(tz)
    return f"{t:%H:%M:%S}.{t.microsecond // 100000}"


def _tag(img, s, x, y_top, y_bot, col, above, fg=(0, 0, 0)):
    """Filled label tag just above y_top (above=True) or just below y_bot; flips inside at the image edges."""
    (tw, th), _ = cv2.getTextSize(s, FONT, 0.45, 1)
    if above:
        ly = y_top - 4 if y_top - th - 6 > 0 else y_top + th + 4
    else:
        ly = y_bot + th + 4 if y_bot + th + 6 < img.shape[0] else y_bot - 4
    cv2.rectangle(img, (x, ly - th - 3), (x + tw + 4, ly + 3), col, -1)
    text(img, s, x + 2, ly, 0.45, fg)


def render(frames, cam_ids, boxes, gid_of, mapping, stats, info, events, tz, ts, lay: Layout = LAYOUTS["landscape"],
           panel_cache: dict | None = None, panel_key=None, panel: bool = True, box_type: str = "combined",
           out: np.ndarray | None = None, plan: np.ndarray | None = None):
    """boxes: camera -> [(ids, xyxy)]; ids holds track_id / person_id and optionally conf (the YOLO score, drawn under
    the box; the ID goes above it). gid_of: (camera, unit_key) -> global_person_id, shown as G###; None = per_camera:
    the box shows the camera's own person_id (ID n, T<track> ? until the gallery names it). An entry whose ids has
    tracked False is a YOLO detection without a track (only drawn with box_type separated).
    box_type combined: one box per track in its ID's color, ID tag above, confidence tag below.
    info["perf"] (optional): one string per camera, drawn at the right of its title bar (fps / latency).
    box_type separated: every YOLO detection a thin green box with a green confidence tag below; every track a red box
    with a red ID tag above.
    panel False: only the camera column, no gallery table / assignments (per_camera has no shared gallery).
    panel_cache / panel_key: the gallery panel only changes when a batch comes back from the service, so a caller
    drawing every frame (main.py) passes a dict and e.g. the number of batches sent; the panel is then redrawn only
    when the key changes (on the Genio board this halves the per-frame cost).
    plan: image shown in the panel instead of the gallery table / assignments (floorplan.py), of the panel's size.
    out: a canvas of the right size to draw into again (saves allocating ~3-6 MB every frame); None = a new one."""
    x0, py = lay.panel
    cw, ch = (lay.w, lay.h) if panel else ((x0, lay.h) if x0 > 0 else (lay.w, py))
    if out is not None and out.shape == (ch, cw, 3):
        canvas = out
        canvas[:] = BG
    else:
        canvas = np.full((ch, cw, 3), BG, np.uint8)
    s = lay.vid_w / frames[0].shape[1]
    # INTER_AREA is only worth its cost for large downscales (3840 -> 960); 1920 -> 1200 looks the same with LINEAR
    interp = cv2.INTER_AREA if s < 0.5 else cv2.INTER_LINEAR
    for idx, (cid, img) in enumerate(zip(cam_ids, frames)):
        y0 = idx * (HEAD_H + lay.vid_h + lay.cam_gap)
        vis = cv2.resize(img, (lay.vid_w, lay.vid_h), interpolation=interp)
        for ids, (x1, y1, x2, y2) in boxes.get(cid, []):
            p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
            sep_conf = ids.get("conf") if box_type == "separated" else None
            if not ids.get("tracked", True):
                if sep_conf is not None:
                    cv2.rectangle(vis, p1, p2, DETECT_GREEN, 1)
                    _tag(vis, f"{sep_conf:.2f}", p1[0], p1[1], p2[1], DETECT_GREEN, above=False)
                continue
            if gid_of is None:
                pid = ids.get("person_id")
                col = gcolor(pid)
                lab = f"ID {pid}" if pid is not None else f"T{ids.get('track_id', '')} ?"
            else:
                key = unit_key(ids)
                g = gid_of.get((cid, key)) if key is not None else None
                col = gcolor(g)
                lab = f"G{g:03d}" if g is not None else "?"
            if box_type == "separated":
                cv2.rectangle(vis, p1, p2, TRACK_RED, 2)
                _tag(vis, lab, p1[0], p1[1], p2[1], TRACK_RED, above=True, fg=WHITE)
                if sep_conf is not None:  # the detection's thin green box on top of the red one
                    cv2.rectangle(vis, p1, p2, DETECT_GREEN, 1)
                    _tag(vis, f"{sep_conf:.2f}", p1[0], p1[1], p2[1], DETECT_GREEN, above=False)
                continue
            cv2.rectangle(vis, p1, p2, col, 2)
            _tag(vis, lab, p1[0], p1[1], p2[1], col, above=True)
            if ids.get("conf") is not None:
                _tag(vis, f"{ids['conf']:.2f}", p1[0], p1[1], p2[1], col, above=False)
        canvas[y0 + HEAD_H:y0 + HEAD_H + lay.vid_h, :lay.vid_w] = vis
        t = ts[idx].astimezone(tz)
        text(canvas, f"camera {cid}", 12, y0 + 28, 0.75, WHITE, 2)
        text(canvas, f"{t:%Y-%m-%d %H:%M:%S}.{t.microsecond // 1000:03d}  frame {info['frame']}", 300, y0 + 28, 0.6, GRAY)
        if info.get("perf"):  # main.py: "fps 25.3  latency 51 ms" per camera, right end of its title bar
            (tw, _), _ = cv2.getTextSize(info["perf"][idx], FONT, 0.6, 1)
            text(canvas, info["perf"][idx], lay.vid_w - tw - 12, y0 + 28, 0.6, WHITE)
    if not panel:
        return canvas

    if plan is not None:
        canvas[py:, x0:] = plan
        return canvas

    # ---- gallery panel (right in landscape, bottom in portrait) ----
    if panel_cache is not None and panel_key is not None and panel_cache.get("key") == panel_key:
        canvas[py:, x0:] = panel_cache["img"]
        return canvas
    W = lay.w
    cv2.rectangle(canvas, (x0, py), (lay.w, lay.h), PANEL, -1)
    text(canvas, info["title"], x0 + 20, py + 40, 0.9, WHITE, 2)
    text(canvas, f"source: {info['source']}   last tick {hms(info['tick'], tz)}   batches sent {info['sent']}   "
                 f"records {info['records']}   POST {info['post_ms']:.0f} ms", x0 + 20, py + 72, 0.5, GRAY)
    text(canvas, f"global persons {stats.get('global_persons', 0)}   local persons mapped "
                 f"{stats.get('local_persons_mapped', 0)}   cross-camera {stats.get('cross_camera_global_persons', 0)}"
                 f"   embeddings stored {stats.get('embeddings', 0)}", x0 + 20, py + 98, 0.5, GRAY)

    unit = "track/person" if any("track_id" in m for m in mapping) else "person_id"
    names = ["global_person_id", f"{cam_ids[0]} {unit}", f"{cam_ids[1]} {unit}", "bank", "last seen"]
    cols = list(zip(names, lay.cols))
    y = py + 140
    for name, dx in cols:
        text(canvas, name, x0 + dx, y, 0.55, WHITE, 1)
    cv2.line(canvas, (x0 + 15, y + 10), (W - 15, y + 10), DIM, 1)
    by_g = defaultdict(list)
    for m in mapping:
        by_g[m["global_person_id"]].append(m)
    y += 40
    row_h = 30
    max_rows = (py + lay.rows_end - y) // row_h
    for g in sorted(by_g, key=lambda g: max(m["last_seen_ts"] for m in by_g[g]), reverse=True)[:max_rows]:
        rows = by_g[g]
        per_cam = {c: ", ".join(unit_label(m) for m in rows if m["camera_id"] == c) for c in cam_ids}
        per_cam = {c: v if len(v) <= lay.max_chars else v[: lay.max_chars - 2] + ".." for c, v in per_cam.items()}
        cross = sum(1 for c in cam_ids if per_cam[c]) > 1
        if cross:
            cv2.rectangle(canvas, (x0 + 12, y - 21), (W - 12, y + 8), CROSS_BG, -1)
        cv2.rectangle(canvas, (x0 + 20, y - 15), (x0 + 36, y + 1), gcolor(g), -1)
        text(canvas, f"G{g:03d}", x0 + 46, y, 0.6, WHITE, 2 if cross else 1)
        for c, (_, dx) in zip(cam_ids, cols[1:3]):
            text(canvas, per_cam[c] or "-", x0 + dx, y, 0.6, WHITE if per_cam[c] else DIM)
        text(canvas, str(rows[0]["bank_size"]), x0 + lay.cols[3], y, 0.55, GRAY)
        text(canvas, hms(max(m["last_seen_ts"] for m in rows), tz), x0 + lay.cols[4], y, 0.55, GRAY)
        y += row_h
    text(canvas, "green row = same person on both cameras;  sorted by last seen", x0 + 20, py + lay.legend_y, 0.45, DIM)

    text(canvas, "Assignments (latest first)", x0 + 20, py + lay.events_y, 0.6, WHITE, 1)
    for i, (line, col) in enumerate(list(events)[: lay.max_events]):
        text(canvas, line, x0 + 20, py + lay.events_y + 30 + i * lay.event_h, 0.5, col)
    if panel_cache is not None and panel_key is not None:
        panel_cache["key"], panel_cache["img"] = panel_key, canvas[py:, x0:].copy()
    return canvas
