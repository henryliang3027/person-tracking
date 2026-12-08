"""Check zero-copy GstBuffer mapping via ctypes (hash(buffer) = GstBuffer*) against PyGObject's info.data."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from person_pipeline.backends.nt98800 import gst_mapped  # noqa: E402

Gst.init(None)
v = sys.argv[1]
p = Gst.parse_launch(f'filesrc location="{v}" ! qtdemux ! h264parse ! v4l2h264dec ! v4l2convert ! '
                     f'video/x-raw,format=NV12,width=1920,height=960 ! appsink name=s sync=false max-buffers=2')
s = p.get_by_name("s")
p.set_state(Gst.State.PLAYING)
t_old = t_new = 0.0
for i in range(60):
    smp = s.emit("pull-sample")
    buf = smp.get_buffer()
    t = time.perf_counter()
    ok, info = buf.map(Gst.MapFlags.READ)
    ref = np.frombuffer(info.data, np.uint8).copy()
    buf.unmap(info)
    t_old += time.perf_counter() - t
    t = time.perf_counter()
    with gst_mapped(buf) as (addr, size, view):
        same = size == ref.size and np.array_equal(view, ref)
        c = view.copy()
    t_new += time.perf_counter() - t
    if not same:
        print("MISMATCH at frame", i, size, ref.size)
        break
else:
    print(f"60 frames identical; PyGObject map+copy {t_old / 60 * 1000:.1f} ms, ctypes map+1 copy {t_new / 60 * 1000:.1f} ms")
p.set_state(Gst.State.NULL)
