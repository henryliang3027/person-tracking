# Models

Model files are not stored in git. Put them here (AMD host) or at the path the platform config names.
The sha256 column lets you check that a copy is the right one: `sha256sum <file>`.

| Platform | File | Config key | Where it lives now | How it was made |
|---|---|---|---|---|
| AMD | `v26_neg10.pt` | `detector.weights` → `../models/v26_neg10.pt` | AMD `~/Documents/Github/ultralytics_yolo_test/v26_neg10.pt` | yolo26s fine-tuned on person_mix_neg10 (1920, 60 epochs); md5 8554998369cd0710cd012028c7b9b95f |
| AMD | `yolo26m.pt` | `detector.weights` → `../models/yolo26m.pt` | AMD `~/Documents/Github/ultralytics_yolo_test/yolo26m.pt` | Ultralytics release |
| AMD | `resnet50_market1501_aicity156.onnx` | `reid.model` → `../models/…onnx` | AMD `~/Documents/Github/ultralytics_yolo_test/` | NVIDIA TAO ReIdentificationNet |
| Genio 720 | `yolov8s_1920_960_int8.dla` | `detector.weights` | Genio `/py/NNstreamer/` | MediaTek Neuron compiler, INT8, 100 calibration frames |
| Genio 720 | `resnet50_market1501_aicity156.onnx` | `reid.model` | Genio `/py/MediaMTX/` | same ONNX as above |
| NT98800 | `v26_neg10_1920x960_ltrb_genio100.bin` | `detector.weights` | NT98800 `/mnt/mtd/` | as the row below, from `v26_neg10.pt` |
| NT98800 | `yolo26s_1920x960_ltrb_genio100.bin` | `detector.weights` | NT98800 `/mnt/mtd/` | `model_conversion/nt98800`: yolo26s.pt → ONNX (end2end=False) → `cut_yolo26_nvt.py --box ltrb` → compiler.V30, YUV420 1920x960 input, the same 100 calibration frames as Genio |
| NT98800 | `reid_resnet50.bin` | `reid.model` | NT98800 `/mnt/mtd/` | `model_conversion/nt98800/gen_config_reid_resnet50.txt`: batch fixed to 1, RGB 128x256 input, mean / std in the NPU, 100 GT person crops |

On the AMD host, link the existing files instead of copying them:

```bash
cd ~/Documents/Github/person-tracking/models
ln -s ~/Documents/Github/ultralytics_yolo_test/v26_neg10.pt .
ln -s ~/Documents/Github/ultralytics_yolo_test/yolo26m.pt .
ln -s ~/Documents/Github/ultralytics_yolo_test/resnet50_market1501_aicity156.onnx .
```

To share models between machines, attach them to a GitHub Release of this repo (one file up to 2 GB) and record
the release tag and sha256 here.
