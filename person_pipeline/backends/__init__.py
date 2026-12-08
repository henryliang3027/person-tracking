"""Platform frame sources that run the detector inside their own decode graph (source.backend).

    genio    MediaTek Genio 720: NNStreamer + YOLOv8 .dla on the NPU          (source.backend nnstreamer)
    nt98800  Novatek NT98800: v4l2 decode + YOLO26 .bin on the NPU (libnvtnpu) (source.backend nvtnpu)

Each module is imported only when its backend is selected, so a platform never needs another one's packages.
"""
