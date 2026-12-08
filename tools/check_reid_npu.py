"""Compare the NPU Re-ID .bin against onnxruntime float embeddings (reid_test.npz from the AMD host).
    python3 tools/check_reid_npu.py /mnt/mtd/reid_resnet50.bin /tmp/reid_test.npz [onnx]"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person_pipeline.config import ReIDConfig  # noqa: E402
from person_pipeline.reid import ReIDExtractor  # noqa: E402

d = np.load(sys.argv[2])
bgr, ref = d["bgr"], d["feat"]
ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
box = np.array([[0, 0, 128, 256]], np.float32)

for model in [sys.argv[1]] + sys.argv[3:]:
    ex = ReIDExtractor(ReIDConfig(model=model, input_size=[128, 256]))
    ex.extract(bgr[0], box)
    t = time.perf_counter()
    feats = np.concatenate([ex.extract(img, box) for img in bgr])
    ms = (time.perf_counter() - t) * 1000 / len(bgr)
    cos = (feats * ref).sum(1)
    # does the ranking survive? same-id pairs vs different-id pairs
    sim, sim_ref = feats @ feats.T, ref @ ref.T
    iu = np.triu_indices(len(bgr), 1)
    corr = np.corrcoef(sim[iu], sim_ref[iu])[0, 1]
    print(f"{model}: {ms:.1f} ms/crop, cosine to float min {cos.min():.3f} mean {cos.mean():.3f}, "
          f"pairwise-similarity correlation {corr:.3f}")
