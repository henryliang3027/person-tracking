"""Box jitter of one still (seated) person across frames: NT98800 NPU output vs float Ultralytics.
Coordinates in the 640x480 frame the board feeds the NPU."""
import re, sys, numpy as np, cv2
from ultralytics import YOLO

TARGET = (403, 343)          # seated woman, center in 640x480 frame
N = 300

def parse_board(path):
    txt = open(path, 'rb').read().replace(b'\\', b'').replace(b'\0', b'').decode('utf8', 'ignore')
    frames = txt.split('ObjectDetection')[1:N + 1]
    out = []
    for f in frames:
        bs = []
        for m in re.finditer(r'"([a-z ]+), class_id=\(uint\)\d+, confidence=\(double\)([\d.]+)[^<]*< ([\d.-]+), ([\d.-]+), ([\d.-]+), ([\d.-]+)', f):
            if m.group(1) == 'person':
                c, x, y, w, h = map(float, m.groups()[1:])
                bs.append((x + w / 2, y + h / 2, w, h, c))
        out.append(bs)
    return out

def run_float(video, model):
    m = YOLO(model); cap = cv2.VideoCapture(video); out = []
    for _ in range(N):
        ok, f = cap.read()
        if not ok: break
        f = cv2.resize(f, (640, 480))
        r = m(f, imgsz=640, conf=0.5, classes=[0], verbose=False)[0]
        out.append([(float((b[0]+b[2])/2), float((b[1]+b[3])/2), float(b[2]-b[0]), float(b[3]-b[1]), float(c))
                    for b, c in zip(r.boxes.xyxy, r.boxes.conf)])
    return out

def track(frames):
    tr = []
    for bs in frames:
        best = min(bs, key=lambda b: (b[0]-TARGET[0])**2 + (b[1]-TARGET[1])**2, default=None)
        if best and abs(best[0]-TARGET[0]) < 30 and abs(best[1]-TARGET[1]) < 40: tr.append(best)
        else: tr.append(None)
    return tr

def report(name, tr):
    v = np.array([t for t in tr if t])
    miss = sum(t is None for t in tr)
    d = np.array([np.subtract(a[:4], b[:4]) for a, b in zip(tr, tr[1:]) if a and b])
    print(f"== {name}: found {len(v)}/{len(tr)} frames (missed {miss})")
    if not len(v): return
    print(f"   mean  cx={v[:,0].mean():6.1f} cy={v[:,1].mean():6.1f} w={v[:,2].mean():5.1f} h={v[:,3].mean():5.1f} conf={v[:,4].mean():.2f}")
    print(f"   std   cx={v[:,0].std():6.2f} cy={v[:,1].std():6.2f} w={v[:,2].std():5.2f} h={v[:,3].std():5.2f} conf={v[:,4].std():.3f}")
    print(f"   frame-to-frame |delta| mean  cx={abs(d[:,0]).mean():5.2f} cy={abs(d[:,1]).mean():5.2f} w={abs(d[:,2]).mean():5.2f} h={abs(d[:,3]).mean():5.2f}"
          f"   max  w={abs(d[:,2]).max():5.1f} h={abs(d[:,3]).max():5.1f}")

for p in sys.argv[1:]:
    report('board ' + p, track(parse_board(p)))
report('float Ultralytics', track(run_float('videos_h264/Easy_51_203_20261123_124935_125035.ts', 'yolo26s.pt')))
