"""Client for a shared-gallery HTTP service: cross-camera global person IDs for main.py --gallery shared.

Speaks the shared-gallery API (POST /track_updates, GET /mapping, POST /reset, GET /health), served by
reid-heatmap's `multi-cam serve` (port 8765, keyed on (camera_id, track_id)).

Each camera keeps its own local gallery (person_id per camera, as in per_camera mode). On every tick (every 1/3 s,
TickClock) each camera's tracks go into one batch; a background thread POSTs the batches in tick order and keeps the
latest global_person_id of every (camera_id, track_id) from the replies. The pipeline never waits for the service:
until a track's first reply arrives it is shown unidentified.

Records carry both track_id and person_id (person_id left out while the track has none: the service rejects null).
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, tzinfo

from .track_update_contract import iso_time
from .track_updates import records_of
from .types import FrameResult

FLUSH_AFTER_S = 1.0  # send a tick without a camera that has not reported it after this long (stalled / dropped)
MAX_QUEUE = 300  # batches waiting for the service (~100 s of ticks); the oldest is dropped beyond this


class GalleryServiceClient:
    def __init__(self, url: str, cameras: list[str], tz: tzinfo, clock, reset: bool = True, timeout_s: float = 10.0,
                 ui: bool = False):
        self.url = url.rstrip("/")
        self.cameras = list(cameras)
        self.tz = tz
        self.clock = clock  # TickClock: only used to turn a tick index back into its time
        self.timeout_s = timeout_s
        self._pending: dict[int, list[dict]] = {}  # tick index -> records collected so far
        self._reported: dict[str, int] = {}  # camera -> newest tick index it reported
        self._first_seen: dict[int, float] = {}  # tick index -> monotonic time its first camera reported
        self._last_sent = -1
        self._gid: dict[tuple[str, int], int] = {}  # (camera_id, track_id) -> global_person_id
        self._lock = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        self.sent = self.failed = self.dropped = self.merges = 0
        self.last_ms = 0.0
        self._last_error = ""
        # gallery UI (--layout): after every batch keep its new / merge events and GET /mapping, like simulate.py
        self.ui = ui
        self.mapping: list[dict] = []
        self.stats: dict = {}
        self.events: deque = deque(maxlen=7)  # (text, color), latest first
        self.last_tick: str | None = None
        self.last_records = 0

        try:
            health = self._call("/health")
        except (OSError, RuntimeError) as e:
            raise SystemExit(f"[gallery-service] cannot reach {self.url} ({e}). Start the service (reid-heatmap: "
                             "docker compose up -d service) or run without it: --gallery-service none") from None
        print(f"[gallery-service] {self.url} health {health}")
        if reset:  # track and person IDs restart at 1 with this program
            self._call("/reset", b"{}")
            print("[gallery-service] reset")
        self._running = True
        self._thread = threading.Thread(target=self._run, name="gallery-service", daemon=True)
        self._thread.start()

    # ---- pipeline side (main thread) ----
    def add(self, camera_id: str, tick: int, result: FrameResult, ts: datetime) -> None:
        """Records of one camera's tick frame; sends every tick all cameras are done with."""
        recs = records_of(result, camera_id, ts, self.tz, id_type="both")
        for r in recs:
            if r["person_id"] is None:
                del r["person_id"]
        self._pending.setdefault(tick, []).extend(recs)
        self._first_seen.setdefault(tick, time.monotonic())
        self._reported[camera_id] = max(tick, self._reported.get(camera_id, tick))
        self._flush()

    def _flush(self, force: bool = False) -> None:
        now = time.monotonic()
        done = min(self._reported.get(c, -1) for c in self.cameras)
        for n in sorted(self._pending):
            if not (force or n <= done or now - self._first_seen[n] > FLUSH_AFTER_S):
                break  # keep tick order: later ticks wait for this one
            recs = self._pending.pop(n)
            self._first_seen.pop(n)
            if n <= self._last_sent:
                continue  # a camera reported a tick that was already sent without it
            self._last_sent = n
            self._enqueue({"tick_ts": iso_time(self.clock.time_of(n), self.tz), "records": recs})

    def _enqueue(self, batch: dict) -> None:
        if self._q.qsize() >= MAX_QUEUE:
            try:
                self._q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
        self._q.put(batch)

    def global_ids(self, camera_id: str, result: FrameResult) -> list[int | None]:
        """Global person ID per detection row (None = not tracked, or no reply for that track yet)."""
        with self._lock:
            return [self._gid.get((camera_id, int(t))) if t >= 0 else None for t in result.track_ids]

    def __len__(self) -> int:
        with self._lock:
            return len(set(self._gid.values()))

    def stats_line(self) -> str:
        line = (f"[gallery-service] sent {self.sent} batches, {self.failed} failed, {self.dropped} dropped, "
                f"queue {self._q.qsize()}, last {self.last_ms:.0f}ms, global ids {len(self)}, merges {self.merges}")
        return line + (f" | last error: {self._last_error}" if self._last_error else "")

    def close(self, wait_s: float = 5.0) -> None:
        self._flush(force=True)
        deadline = time.monotonic() + wait_s
        while not self._q.empty() and time.monotonic() < deadline:
            time.sleep(0.05)
        self._running = False
        self._thread.join(timeout=1.0)
        print(self.stats_line())

    # ---- sender thread ----
    def _run(self) -> None:
        while self._running:
            try:
                batch = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t = time.perf_counter()
            try:
                res = self._call("/track_updates", json.dumps(batch, separators=(",", ":")).encode())
            except Exception as e:  # service down or batch rejected: keep running, IDs just stop updating
                self.failed += 1
                self._last_error = str(e)
                continue
            self.last_ms = (time.perf_counter() - t) * 1000
            self.sent += 1
            self.merges += len(res.get("merges") or [])
            with self._lock:
                for a in res.get("assignments", []):
                    tid = a.get("track_id")
                    if tid is not None and a.get("global_person_id") is not None:
                        self._gid[(a["camera_id"], int(tid))] = int(a["global_person_id"])
            if self.ui:
                self._update_ui(batch, res)

    def _update_ui(self, batch: dict, res: dict) -> None:
        from .gallery_ui import gcolor, hms, unit_label

        tick = hms(batch["tick_ts"], self.tz)
        events = []
        for a in res.get("assignments", []):
            if a.get("status") == "new":
                g = a["global_person_id"]
                events.append((f"{tick}  {a['camera_id']} {unit_label(a)} -> G{g:03d}  new (provisional)", gcolor(g)))
        for mg in res.get("merges") or []:
            how = "cross-camera merge" if mg["cross_camera"] else "same-camera merge"
            events.append((f"{tick}  G{mg['from']:03d} -> G{mg['into']:03d}  {how} (score {mg['similarity']:.2f})",
                           (120, 255, 120)))
        try:
            m = self._call("/mapping")
        except Exception as e:
            self._last_error = f"/mapping: {e}"
            m = None
        with self._lock:
            self.events.extendleft(events)
            self.last_tick, self.last_records = batch["tick_ts"], len(batch["records"])
            if m is not None:
                self.mapping, self.stats = m.get("mapping", []), m.get("stats", {})

    def ui_state(self) -> dict:
        """Snapshot for gallery_ui.render (main thread)."""
        with self._lock:
            return {"mapping": list(self.mapping), "stats": dict(self.stats), "events": list(self.events),
                    "gid": dict(self._gid), "tick": self.last_tick, "records": self.last_records,
                    "sent": self.sent, "post_ms": self.last_ms}

    def _call(self, path: str, body: bytes | None = None) -> dict:
        req = urllib.request.Request(self.url + path, data=body, method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path} HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
