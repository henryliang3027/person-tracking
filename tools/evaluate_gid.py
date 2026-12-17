"""Evaluate live multi-camera runs against labelled ground truth: Recall, IDF1, ID switches and fps, from raw files only.

    python evaluate_gid.py eval.json --out results/          (inside the reid-heatmap container, see run_evaluate_gid.sh)

Every number in the output table comes from this script; nothing is typed in by hand. The same rules apply to every
platform and clip.

Inputs (eval.json, paths relative to that file):
    {"window": "20261123_124935_125035", "gt_fps": 15, "tick_s": 0.3333333333,
     "gt":       {"51_203": ".../gt.txt", "51_205": ".../gt.txt"},     per-camera MOT ground truth, every person boxed
     "tracklets": ".../tracklets.jsonl", "truth": ".../truth.json",    cross-camera labels (P1, P2, ...)
     "platforms": {"AMD": {"runs": ["a_r1.jsonl", ...], "fps_logs": ["show.log"]}, ...}}
  runs      track-update batches exactly as main.py sent them to the global-ID service (recorded by a logging proxy)
  fps_logs  main.py output holding its "[stats cam1] fps ..." lines

Method
  1. Cross-camera ground truth: gt.txt ids are per camera. Each is given the truth.json person label its boxes overlap
     most (IoU >= 0.5, same moment). An id without any label stays a person of its own.
  2. Sampling: fixed ticks, window start + k * tick_s, over the whole window, for every camera. A tick a platform did not
     send counts as "nothing detected", so its ground-truth boxes are misses.
  3. Ground-truth boxes are taken at the timestamp of the sent record (linear interpolation between two gt.txt frames).
     No time offset is searched or applied.
  4. Global IDs: the batches are replayed, in order, through the reid-heatmap LiveAssociator (the code of the service).
     live = the ID returned when the box was sent; final = the ID of its track after the last batch.
  5. IDF1 as groundtruth/eval_idf1.py and TrackEval (Ristani et al. 2016), over both cameras together:
     2 IDTP / (GT boxes + predicted boxes); one-to-one matching of persons and global IDs over the whole clip. Missed
     people, false boxes and different IDs on two cameras all cost. gt.txt rows with conf 0 are ignore regions: dropped
     together with the predicted boxes on them.
  6. Recall = GT boxes found / GT boxes. Precision = predicted boxes on a GT box / predicted boxes.
  7. ID switches: per person and camera, how often the live global ID differs from the one at the previous tick where the
     person was found; summed over persons and cameras. (Not MOTA's IDSW.)
  8. fps: mean of the "fps" values of all [stats camN] lines of a log, all cameras.
  Platform rows are plain means over the runs.

For checking with other tools, --out also gets MOT files of every run: mot/gt_<run>.txt and mot/<run>_{live,final}.txt
(camera c's frames are offset by c * 1,000,000), to be scored with groundtruth/eval_idf1.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU = 0.5
TZ = timezone(timedelta(hours=8))  # clip names are Asia/Taipei
CAM_OFFSET = 1_000_000


def iou(a, b) -> np.ndarray:
    """(n, 4), (m, 4) xyxy -> (n, m)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    i = w * h
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / (area(a)[:, None] + area(b)[None] - i + 1e-9)


def epoch(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class GroundTruth:
    """Per-camera MOT ground truth, readable at any moment, with cross-camera person labels."""

    def __init__(self, files: dict[str, Path], fps: float, start: float):
        self.fps, self.start = fps, start
        self.rows = {}
        for cam, path in files.items():
            ids = defaultdict(dict)
            for line in path.read_text().splitlines():
                v = [float(x) for x in line.split(",")[:7]]
                if len(v) >= 6:
                    f, i, x, y, w, h = v[:6]
                    ids[int(i)][int(f)] = ((x, y, x + w, y + h), len(v) < 7 or v[6] != 0)
            self.rows[cam] = ids
        self.label: dict[tuple[str, int], str] = {}

    def at(self, cam: str, t: float) -> list[tuple[int, tuple, bool]]:
        """(gt id, box, scored) of everybody present at time t. MOT frame 1 = window start."""
        f = (t - self.start) * self.fps + 1
        a = int(np.floor(f + 1e-6))
        r = max(0.0, f - a)
        out = []
        for i, frames in self.rows[cam].items():
            p, q = frames.get(a), frames.get(a + 1)
            if r > 1e-3 and p and q:
                out.append((i, tuple((1 - r) * u + r * v for u, v in zip(p[0], q[0])), p[1] and q[1]))
            elif p and r <= 0.5:
                out.append((i, p[0], p[1]))
            elif q and r > 0.5:
                out.append((i, q[0], q[1]))
        return out

    def assign_labels(self, tracklets: Path, truth: Path) -> dict:
        person = {(r["camera_id"], r["local_track_id"]): r["person_id"] for r in json.loads(truth.read_text("utf-8-sig"))
                  if not (r.get("exclude") or r.get("unsure"))}
        votes = defaultdict(Counter)
        for t in load_jsonl(tracklets):
            who, cam = person.get((t["camera_id"], t["local_track_id"])), t["camera_id"]
            if who is None or cam not in self.rows:
                continue
            for fr in t["frames"]:
                g = self.at(cam, epoch(fr["ts"]))
                if g:
                    m = iou([x[1] for x in g], [fr["bbox"]])[:, 0]
                    if m.max() >= IOU:
                        votes[cam, g[int(m.argmax())][0]][who] += 1
        report = {}
        for cam, ids in self.rows.items():
            for i in ids:
                v = votes[cam, i]
                self.label[cam, i] = v.most_common(1)[0][0] if v else f"{cam}#{i}"
                report[f"{cam}#{i}"] = {"label": self.label[cam, i], "votes": dict(v), "frames": len(ids[i]),
                                        "scored_frames": sum(s for _, s in ids[i].values())}
        return report


def new_gallery(site: str):
    from multi_cam.association import DEFAULT_THRESHOLD
    from multi_cam.cli import _live

    g = _live(argparse.Namespace(cameras=None, topology=None, site=site, threshold=DEFAULT_THRESHOLD, refine=False,
                                 no_floor_penalty="0.0", camera_means=None))
    g.reset()
    return g


def replay(batches: list[dict], site: str) -> list[dict]:
    """Every sent record with its live and final global ID."""
    gallery, out = new_gallery(site), []
    for b in batches:
        ids = {(a["camera_id"], a["track_id"]): a["global_person_id"] for a in gallery.submit(b)["assignments"]}
        for r in b["records"]:
            k = (r["camera_id"], r["track_id"])
            out.append({"tick": epoch(b["tick_ts"]), "t": epoch(r["timestamp"]), "cam": k[0], "track": k, "box": r["bbox"],
                        "live": ids[k]})
    final = {(m["camera_id"], m["track_id"]): m["global_person_id"] for m in gallery.mapping()}
    for r in out:
        r["final"] = final[r["track"]]
    return out


def idf1(frames: list[tuple[list, list]]) -> dict:
    """frames: [(gt [(id, box)], pred [(id, box)])]. Same counting as groundtruth/eval_idf1.py."""
    overlap, n_gt, n_pred = Counter(), 0, 0
    for g, p in frames:
        n_gt, n_pred = n_gt + len(g), n_pred + len(p)
        if g and p:
            for a, b in zip(*np.nonzero(iou([x[1] for x in g], [x[1] for x in p]) >= IOU)):
                overlap[g[a][0], p[b][0]] += 1
    gi, pi = sorted({a for a, _ in overlap}), sorted({b for _, b in overlap})
    m = np.array([[overlap[a, b] for b in pi] for a in gi]).reshape(len(gi), len(pi))
    r, c = linear_sum_assignment(-m)
    idtp = int(m[r, c].sum())
    return {"idf1": 2 * idtp / (n_gt + n_pred), "idtp": idtp, "gt": n_gt, "pred": n_pred}


def evaluate_run(path: Path, gt: GroundTruth, ticks: np.ndarray, tick_s: float, site: str, mot: Path, pid: dict) -> dict:
    records = replay(load_jsonl(path), site)
    by = defaultdict(list)
    for r in records:
        k = int(round((r["tick"] - ticks[0]) / tick_s))
        if 0 <= k < len(ticks):
            by[k, r["cam"]].append(r)
    frames = {"live": [], "final": []}
    found = dropped = on_gt = 0
    shown: dict[tuple, list] = defaultdict(list)
    lines = {"gt": [], "live": [], "final": []}
    for c, cam in enumerate(gt.rows):
        for k, t in enumerate(ticks):
            rec = by.get((k, cam), [])
            here = gt.at(cam, rec[0]["t"] if rec else t)
            ignore = [b for _, b, s in here if not s]
            g = [(gt.label[cam, i], b) for i, b, s in here if s]
            if ignore and rec:
                keep = iou([r["box"] for r in rec], ignore).max(1) < IOU
                dropped += int((~keep).sum())
                rec = [r for r, ok in zip(rec, keep) if ok]
            for key in frames:
                frames[key].append((g, [(r[key], r["box"]) for r in rec]))
            if g and rec:
                m = iou([b for _, b in g], [r["box"] for r in rec])
                found += int((m.max(1) >= IOU).sum())
                on_gt += int((m.max(0) >= IOU).sum())
                a, b = linear_sum_assignment(-np.where(m >= IOU, m, 0))
                for i, j in zip(a, b):
                    if m[i, j] >= IOU:
                        shown[g[i][0], cam].append(rec[j]["live"])
            f = c * CAM_OFFSET + k + 1
            row = lambda i, x: f"{f},{i},{x[0]:.3f},{x[1]:.3f},{x[2] - x[0]:.3f},{x[3] - x[1]:.3f},1,1,1"
            lines["gt"] += [row(pid[w], b) for w, b in g]
            for key in ("live", "final"):
                lines[key] += [row(r[key], r["box"]) for r in rec]
    mot.mkdir(parents=True, exist_ok=True)
    (mot / f"gt_{path.stem}.txt").write_text("\n".join(lines["gt"]) + "\n")
    for key in ("live", "final"):
        (mot / f"{path.stem}_{key}.txt").write_text("\n".join(lines[key]) + "\n")
    live, final = idf1(frames["live"]), idf1(frames["final"])
    switches = {f"{w}@{cam}": sum(x != y for x, y in zip(s, s[1:])) for (w, cam), s in sorted(shown.items())}
    return {"run": path.name, "ticks_sent": len({k for k, _ in by}), "ticks": len(ticks), "gt_boxes": live["gt"],
            "pred_boxes": live["pred"], "found": found, "ignored_pred_boxes": dropped, "recall": found / live["gt"],
            "precision": on_gt / live["pred"], "idf1_live": live["idf1"], "idf1_final": final["idf1"],
            "idtp_live": live["idtp"], "idtp_final": final["idtp"], "id_switches": sum(switches.values()),
            "id_switches_by_person": switches}


def read_fps(path: Path) -> dict:
    text = path.read_text(errors="replace")
    fps = [float(x) for x in re.findall(r"\[stats cam\d+\] fps ([\d.]+)", text)]
    ui = [float(x) for x in re.findall(r"\[stats ui\] ([\d.]+) fps", text)]
    if not fps:
        raise SystemExit(f"{path}: no [stats camN] lines")
    return {"log": path.name, "lines": len(fps), "fps": float(np.mean(fps)), "ui_fps": float(np.mean(ui)) if ui else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--site", default="config/site/floorplan.json", help="floor plan the service runs with")
    a = ap.parse_args()
    cfg, base = json.loads(a.config.read_text("utf-8-sig")), a.config.resolve().parent
    day, t0, t1 = cfg["window"].split("_")
    start, end = (datetime.strptime(day + x, "%Y%m%d%H%M%S").replace(tzinfo=TZ).timestamp() for x in (t0, t1))
    ticks = start + np.arange(int(round((end - start) / cfg["tick_s"]))) * cfg["tick_s"]
    gt = GroundTruth({c: base / p for c, p in cfg["gt"].items()}, cfg["gt_fps"], start)
    labels = gt.assign_labels(base / cfg["tracklets"], base / cfg["truth"])
    pid = {w: n + 1 for n, w in enumerate(sorted(set(gt.label.values())))}
    a.out.mkdir(parents=True, exist_ok=True)

    result = {"config": cfg, "gt_labels": labels, "platforms": {}}
    for name, p in cfg["platforms"].items():
        runs = [evaluate_run(base / r, gt, ticks, cfg["tick_s"], a.site, a.out / "mot", pid) for r in p["runs"]]
        logs = [read_fps(base / x) for x in p.get("fps_logs", [])]
        keys = ("recall", "precision", "idf1_live", "idf1_final", "id_switches", "gt_boxes", "pred_boxes", "found")
        mean = {k: float(np.mean([r[k] for r in runs])) for k in keys}
        mean["fps"] = float(np.mean([x["fps"] for x in logs])) if logs else None
        ui = [x["ui_fps"] for x in logs if x["ui_fps"] is not None]
        mean["ui_fps"] = float(np.mean(ui)) if ui else None
        result["platforms"][name] = {"mean": mean, "runs": runs, "fps_logs": logs}
    (a.out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))

    cols = ["ticks_sent", "gt_boxes", "pred_boxes", "found", "recall", "precision", "idf1_live", "idf1_final", "id_switches"]
    with (a.out / "per_run.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["platform", "run", *cols])
        for name, p in result["platforms"].items():
            for r in p["runs"]:
                w.writerow([name, r["run"], *(round(r[c], 4) for c in cols)])
    num = lambda v, d: "-" if v is None else f"{v:.{d}f}"
    rows = [("fps per camera (display on)", "fps", 1), ("display fps", "ui_fps", 1), ("Recall", "recall", 3), ("Precision", "precision", 3),
            ("IDF1 live", "idf1_live", 3), ("IDF1 final", "idf1_final", 3), ("ID switches", "id_switches", 1)]
    names = list(result["platforms"])
    table = [f"| {cfg['window']} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    table += [f"| {t} | " + " | ".join(num(result["platforms"][n]["mean"][k], d) for n in names) + " |" for t, k, d in rows]
    table += ["| runs / fps logs | " + " | ".join(f"{len(result['platforms'][n]['runs'])} / {len(result['platforms'][n]['fps_logs'])}" for n in names) + " |"]
    (a.out / "table.md").write_text("\n".join(table) + "\n")
    print("\n".join(table), "\n")
    print((a.out / "per_run.csv").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
