"""Time the pieces of the combined view on this machine, standalone (no pipeline running).
    python3 tools/bench_ui.py [n_boxes_per_camera]"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person_pipeline.gallery_ui import LAYOUTS, render  # noqa: E402

N = 50
nb = int(sys.argv[1]) if len(sys.argv) > 1 else 10
rng = np.random.default_rng(0)
nv12 = [rng.integers(0, 255, (960 * 3 // 2, 1920), np.uint8) for _ in range(2)]


def t(fn, n=N):
    fn()
    s = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - s) / n * 1000


print(f"cv2 threads {cv2.getNumThreads()}, boxes/camera {nb}")
print(f"NV12 -> BGR 1920x960           {t(lambda: cv2.cvtColor(nv12[0], cv2.COLOR_YUV2BGR_NV12)):6.1f} ms")
print(f"NV12 copy (2.7 MB)             {t(lambda: nv12[0].copy()):6.1f} ms")
bgr = [cv2.cvtColor(f, cv2.COLOR_YUV2BGR_NV12) for f in nv12]
print(f"resize 1920x960 -> 960x480     {t(lambda: cv2.resize(bgr[0], (960, 480), interpolation=cv2.INTER_LINEAR)):6.1f} ms")
print(f"NV12 -> BGR at 960x480 (resize NV12 planes first) "
      f"{t(lambda: cv2.cvtColor(np.vstack([cv2.resize(nv12[0][:960], (960, 480)), cv2.resize(nv12[0][960:].reshape(480, 960, 2), (480, 240)).reshape(240, 960)]), cv2.COLOR_YUV2BGR_NV12)):6.1f} ms")
print(f"canvas alloc 1080x960x3        {t(lambda: np.full((1080, 960, 3), 24, np.uint8)):6.1f} ms")
print(f"canvas alloc 1080x1920x3       {t(lambda: np.full((1080, 1920, 3), 24, np.uint8)):6.1f} ms")

boxes = {}
for cid in ("51_203", "51_205"):
    b = []
    for i in range(nb):
        x, y = rng.uniform(0, 1700), rng.uniform(0, 700)
        b.append(({"track_id": i, "person_id": i, "tracked": True, "conf": 0.8}, np.array([x, y, x + 120, y + 250])))
    boxes[cid] = b
ts = [datetime.now(timezone.utc)] * 2
lay = LAYOUTS["landscape"]
info = {"frame": 123, "perf": ["fps 14.0  throughput 22.0"] * 2}
for bt in ("combined", "separated"):
    ms = t(lambda: render(bgr, ["51_203", "51_205"], boxes, None, [], {}, info, [], timezone.utc, ts, lay, panel=False,
                          box_type=bt))
    print(f"render per_camera {bt:9s}     {ms:6.1f} ms")
nobox = {c: [] for c in boxes}
print(f"render, no boxes               "
      f"{t(lambda: render(bgr, ['51_203', '51_205'], nobox, None, [], {}, info, [], timezone.utc, ts, lay, panel=False)):6.1f} ms")
