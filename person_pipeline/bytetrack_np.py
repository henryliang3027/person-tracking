"""ByteTrack in plain NumPy (+ lap), for machines without torch / ultralytics (e.g. the MediaTek Genio board).

A port of ultralytics.trackers.byte_tracker.BYTETracker (8.4.x) with the same association stages, thresholds and
Kalman filter, so tracks behave like the GPU pipeline's `tracker_type: bytetrack`. GMC is not supported (fixed
cameras use gmc_method: none anyway). update() takes the same input and returns the same (M, 8) array
[x1, y1, x2, y2, track_id, score, cls, idx].
"""

from __future__ import annotations

import itertools

import numpy as np

try:
    import lap
except ImportError:  # slower fallback, same result
    lap = None


# ---------------------------------------------------------------- Kalman filter (x, y, aspect, h + velocities)
class KalmanFilterXYAH:
    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray):
        mean = np.r_[measurement, np.zeros_like(measurement)]
        p, v, h = self._std_weight_position, self._std_weight_velocity, measurement[3]
        std = [2 * p * h, 2 * p * h, 1e-2, 2 * p * h, 10 * v * h, 10 * v * h, 1e-5, 10 * v * h]
        return mean, np.diag(np.square(std))

    def multi_predict(self, mean: np.ndarray, covariance: np.ndarray):
        p, v, h = self._std_weight_position, self._std_weight_velocity, mean[:, 3]
        std_pos = [p * h, p * h, 1e-2 * np.ones_like(h), p * h]
        std_vel = [v * h, v * h, 1e-5 * np.ones_like(h), v * h]
        sqr = np.square(np.r_[std_pos, std_vel]).T
        motion_cov = np.asarray([np.diag(s) for s in sqr])
        mean = mean @ self._motion_mat.T
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray):
        p, h = self._std_weight_position, mean[3]
        innovation_cov = np.diag(np.square([p * h, p * h, 1e-1, p * h]))
        mean = self._update_mat @ mean
        covariance = self._update_mat @ covariance @ self._update_mat.T
        return mean, covariance + innovation_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        projected_mean, projected_cov = self.project(mean, covariance)
        # K = P H^T S^-1, solved without forming the inverse (S is symmetric positive definite)
        kalman_gain = np.linalg.solve(projected_cov, (covariance @ self._update_mat.T).T).T
        innovation = measurement - projected_mean
        new_mean = mean + innovation @ kalman_gain.T
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance


# ---------------------------------------------------------------- matching helpers
def linear_assignment(cost: np.ndarray, thresh: float):
    """(matches [[row, col], ...], unmatched rows, unmatched cols) with every match cost <= thresh."""
    if cost.size == 0:
        return np.empty((0, 2), int), list(range(cost.shape[0])), list(range(cost.shape[1]))
    if lap is not None:
        _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
        matches = [[i, j] for i, j in enumerate(x) if j >= 0]
        return matches, list(np.where(x < 0)[0]), list(np.where(y < 0)[0])
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(cost)
    matches = [[r, c] for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    mr, mc = {m[0] for m in matches}, {m[1] for m in matches}
    return matches, [r for r in range(cost.shape[0]) if r not in mr], [c for c in range(cost.shape[1]) if c not in mc]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, 4) x (M, 4) xyxy -> (N, M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def iou_distance(atracks: list, btracks: list) -> np.ndarray:
    if not atracks or not btracks:
        return np.zeros((len(atracks), len(btracks)), np.float32)
    a = np.asarray([t.xyxy for t in atracks], np.float32)
    b = np.asarray([t.xyxy for t in btracks], np.float32)
    return 1 - _iou(a, b)


def fuse_score(cost: np.ndarray, detections: list) -> np.ndarray:
    if cost.size == 0:
        return cost
    scores = np.array([d.score for d in detections])
    return 1 - (1 - cost) * scores[None, :]


# ---------------------------------------------------------------- tracks
class TrackState:
    New, Tracked, Lost, Removed = 0, 1, 2, 3


class STrack:
    shared_kalman = KalmanFilterXYAH()

    def __init__(self, xywh: np.ndarray, score: float, cls, idx: int):
        cx, cy, w, h = xywh
        self._tlwh = np.asarray([cx - w / 2, cy - h / 2, w, h], np.float32)
        self.kalman_filter = None
        self.mean = self.covariance = None
        self.is_activated = False
        self.score, self.cls, self.idx = score, cls, idx
        self.tracklet_len = 0
        self.state = TrackState.New
        self.track_id = 0
        self.frame_id = self.start_frame = 0
        self.next_id = None

    @property
    def end_frame(self) -> int:
        return self.frame_id

    @staticmethod
    def multi_predict(stracks: list[STrack]) -> None:
        if not stracks:
            return
        mean = np.asarray([st.mean.copy() for st in stracks])
        cov = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                mean[i][7] = 0
        mean, cov = STrack.shared_kalman.multi_predict(mean, cov)
        for st, m, c in zip(stracks, mean, cov):
            st.mean, st.covariance = m, c

    def activate(self, kalman_filter: KalmanFilterXYAH, frame_id: int) -> None:
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = self.start_frame = frame_id

    def re_activate(self, new_track: STrack, frame_id: int) -> None:
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score, self.cls, self.idx = new_track.score, new_track.cls, new_track.idx

    def update(self, new_track: STrack, frame_id: int) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score, self.cls, self.idx = new_track.score, new_track.cls, new_track.idx

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed

    @property
    def tlwh(self) -> np.ndarray:
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def xyxy(self) -> np.ndarray:
        ret = self.tlwh
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
        ret = np.asarray(tlwh, np.float64).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    @property
    def result(self) -> list[float]:
        return [*self.xyxy.tolist(), self.track_id, self.score, self.cls, self.idx]


def _joint(a: list, b: list) -> list:
    ids = {t.track_id for t in a}
    return a + [t for t in b if t.track_id not in ids]


def _sub(a: list, b: list) -> list:
    ids = {t.track_id for t in b}
    return [t for t in a if t.track_id not in ids]


def _remove_duplicates(a: list, b: list, dup_thresh: float = 0.15) -> tuple[list, list]:
    pdist = iou_distance(a, b)
    dupa, dupb = set(), set()
    for p, q in zip(*np.where(pdist < dup_thresh)):
        if a[p].frame_id - a[p].start_frame > b[q].frame_id - b[q].start_frame:
            dupb.add(q)
        else:
            dupa.add(p)
    return [t for i, t in enumerate(a) if i not in dupa], [t for i, t in enumerate(b) if i not in dupb]


# ---------------------------------------------------------------- tracker
class BYTETracker:
    """args: track_high_thresh, track_low_thresh, new_track_thresh, track_buffer, match_thresh, fuse_score."""

    def __init__(self, args):
        self.args = args
        self.tracked_stracks: list[STrack] = []
        self.lost_stracks: list[STrack] = []
        self.removed_stracks: list[STrack] = []
        self.frame_id = 0
        self.max_frames_lost = args.track_buffer
        self.kalman_filter = KalmanFilterXYAH()
        self._ids = itertools.count(1)  # IDs are per tracker

    def _dists(self, tracks: list, dets: list) -> np.ndarray:
        d = iou_distance(tracks, dets)
        return fuse_score(d, dets) if getattr(self.args, "fuse_score", True) else d

    def update(self, results, img: np.ndarray | None = None, **kwargs) -> np.ndarray:
        """results exposes .xywh (N, 4 center-wh), .conf, .cls. Returns (M, 8) [x1 y1 x2 y2 id score cls idx]."""
        self.frame_id += 1
        activated, refind, lost, removed = [], [], [], []

        scores, xywh, cls = np.asarray(results.conf), np.asarray(results.xywh), np.asarray(results.cls)
        valid = (xywh[:, 2] > 0) & (xywh[:, 3] > 0) if len(scores) else np.zeros(0, bool)
        mask_high = valid & (scores >= self.args.track_high_thresh)
        mask_low = valid & (scores > self.args.track_low_thresh) & (scores < self.args.track_high_thresh)
        detections = [STrack(xywh[i], float(scores[i]), float(cls[i]), int(i)) for i in np.flatnonzero(mask_high)]
        detections_second = [STrack(xywh[i], float(scores[i]), float(cls[i]), int(i)) for i in np.flatnonzero(mask_low)]
        for t in detections + detections_second:
            t.next_id = self._ids.__next__

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked = [t for t in self.tracked_stracks if t.is_activated]
        pool = _joint(tracked, self.lost_stracks)
        STrack.multi_predict(pool)

        # 1) every track (tracked + lost) vs high-score detections
        matches, u_track, u_detection = linear_assignment(self._dists(pool, detections), self.args.match_thresh)
        for it, idet in matches:
            self._apply(pool[it], detections[idet], activated, refind)

        # 2) still-unmatched tracked tracks vs low-score detections
        r_tracked = [pool[i] for i in u_track if pool[i].state == TrackState.Tracked]
        if r_tracked and detections_second:
            matches, u_track2, _ = linear_assignment(iou_distance(r_tracked, detections_second), 0.5)
            for it, idet in matches:
                self._apply(r_tracked[it], detections_second[idet], activated, refind)
        else:
            u_track2 = list(range(len(r_tracked)))
        for it in u_track2:
            r_tracked[it].mark_lost()
            lost.append(r_tracked[it])

        # 3) unconfirmed (seen once) tracks vs leftover high-score detections
        detections = [detections[i] for i in u_detection]
        if unconfirmed:
            matches, u_unconfirmed, u_detection = linear_assignment(self._dists(unconfirmed, detections), 0.7)
            for it, idet in matches:
                unconfirmed[it].update(detections[idet], self.frame_id)
                activated.append(unconfirmed[it])
            for it in u_unconfirmed:
                unconfirmed[it].mark_removed()
                removed.append(unconfirmed[it])
        else:
            u_detection = list(range(len(detections)))

        # 4) new tracks
        for inew in u_detection:
            t = detections[inew]
            if t.score >= self.args.new_track_thresh:
                t.activate(self.kalman_filter, self.frame_id)
                activated.append(t)

        for t in self.lost_stracks:
            if self.frame_id - t.end_frame > self.max_frames_lost:
                t.mark_removed()
                removed.append(t)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = _joint(_joint(self.tracked_stracks, activated), refind)
        self.lost_stracks = _sub(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.lost_stracks = _sub(self.lost_stracks, self.removed_stracks)
        self.tracked_stracks, self.lost_stracks = _remove_duplicates(self.tracked_stracks, self.lost_stracks)
        self.removed_stracks.extend(removed)
        self.removed_stracks = self.removed_stracks[-1000:]
        return np.asarray([t.result for t in self.tracked_stracks if t.is_activated], np.float32)

    def _apply(self, track: STrack, det: STrack, activated: list, refind: list) -> None:
        if track.state == TrackState.Tracked:
            track.update(det, self.frame_id)
            activated.append(track)
        else:
            track.re_activate(det, self.frame_id)
            refind.append(track)
