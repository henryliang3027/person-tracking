# Person Tracking：多攝影機人員偵測、追蹤與 Re-ID

同一份程式跑在三個平台（AMD 主機、MediaTek Genio 720、Novatek NT98800），平台差異只在 `configs/` 的設定檔和
`person_pipeline/backends/` 的解碼／偵測後端。

## 1. 執行範例（輸入：184542 兩支測試影片）

第一支影片當 cam1（51_203），第二支當 cam2（51_205）。用錄影檔測試時一定要加 `--no-cupola`。

**AMD 主機**

```bash
cd ~/Documents/Github/person-tracking
../ultralytics_yolo_test/pvenv/bin/python main.py \
    --source /run/media/ubuntu/TRANS32_2/30FPS/RTMP/Sample/51_203_20261201_184542_184642.mp4 \
             /run/media/ubuntu/TRANS32_2/30FPS/RTMP/Sample/51_205_20261201_184542_184642.mp4 \
    --no-cupola --box-type separated
```

用 ssh 登入 AMD 主機時沒有顯示環境，程式會自動改成不開視窗。要讓畫面顯示在 AMD 主機的螢幕上（桌面需已登入），
執行前先設定：

```bash
export XDG_RUNTIME_DIR=/run/user/1000 DISPLAY=:0
export XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.* | head -1)   # 檔名每次登入桌面都會變
```

**NT98800**（要用 `scripts/run_nt98800.sh`，它會設定 Novatek 的 GStreamer 環境並指定 `configs/nt98800.yaml`）

```bash
cd /root/person-tracking && bash scripts/run_nt98800.sh \
    --source /mnt/mtd/integrate_videos_30fps/51_203_20261201_184542_184642.mp4 \
             /mnt/mtd/integrate_videos_30fps/51_205_20261201_184542_184642.mp4 \
    --no-cupola --box-type separated --sink wayland
```

NT98800 的硬體解碼器只吃 H.264，這兩支是原始 4K MPEG-4 轉成的 H.264 1920×960 版本。

**Genio 720**（Yocto，沒有 git：先在 AMD 主機執行 `scripts/deploy_genio.sh` 部署到 `/py/integrate`）

```bash
cd /py/integrate && python3 main.py \
    --source 51_203_20261201_184542_184642.mp4 51_205_20261201_184542_184642.mp4 \
    --no-cupola --box-type separated --sink opencv
```

**開啟 global ID（shared gallery）**：三個平台都是在上面的指令最後加上

```bash
--gallery shared --gallery-service http://127.0.0.1:8765
```

前提是本機已經跑著 gallery service（見第 4 節）。

### 常用指令（輸入：20261123_124935_125035，開啟 global ID）

**AMD 主機**（1920×960、30 fps；這個 30 fps 版本是從 15 fps 補幀而來，不是原生 30 fps）

```bash
cd ~/Documents/Github/person-tracking; ../ultralytics_yolo_test/pvenv/bin/python main.py --source /run/media/ubuntu/TRANS32_2/20261123_124935_125035/1920x960_30fps/51_203_20261123_124935_125035.mp4 /run/media/ubuntu/TRANS32_2/20261123_124935_125035/1920x960_30fps/51_205_20261123_124935_125035.mp4 --no-cupola --sink opencv --gallery shared --gallery-service http://127.0.0.1:8765
```

**NT98800**（1920×960、15 fps）

```bash
cd /root/person-tracking; bash scripts/run_nt98800.sh --source /mnt/mtd/integrate_videos_15fps/51_203_20261123_124935_125035.mp4 /mnt/mtd/integrate_videos_15fps/51_205_20261123_124935_125035.mp4 --no-cupola --sink wayland --gallery shared --gallery-service http://127.0.0.1:8765
```

## 2. 參數

| 參數 | 用途 | 使用方式 |
|---|---|---|
| `--source` | 輸入來源，每支攝影機一個，依序取代設定檔 `cameras` 的 url；給幾個就跑幾支 | `--source a.mp4 b.mp4`（空白或逗號分隔）；可以是影片檔或 RTSP URL。不加就讀設定檔裡的 live 攝影機 |
| `--config` | 設定檔 | 預設：repo 根目錄的 `config.yaml`，沒有就用 `configs/amd.yaml`。NT98800 由 `run_nt98800.sh` 指定 |
| `--no-cupola` | 不推送框到 Cupola360 | 用錄影檔測試時一定要加，否則框會畫到真實攝影機的畫面上 |
| `--gallery` | ID 模式 | `per_camera`：每支攝影機各自編號（預設）；`shared`：同一個人在每支攝影機都是同一個 global ID |
| `--gallery-service` | shared 模式連哪個 gallery service | `--gallery-service http://127.0.0.1:8765`；`none` = 不用 service，改用程式內建的 shared gallery |
| `--sink` | 顯示方式 | `opencv`：桌面上的 OpenCV 視窗（按 `q` 結束）；`kmssink`：全螢幕直出 HDMI（NT98800，執行時會暫停 weston 桌面）；`wayland`：weston 上的全螢幕視窗。後兩者用 Ctrl+C 結束 |
| `--layout` | 視窗版面 | `landscape`：兩支攝影機放在同一個 1920×1080 視窗；`portrait`：1200×1920（Genio 面板）；`cameras`：一支攝影機一個視窗 |
| `--box-type` | 框的畫法 | `combined`：每個 track 一個框，顏色跟著 ID；`separated`：紅色追蹤框 + ID、綠色偵測框 + 信心值 |
| `--floorplan [設定檔]` | 右側改顯示平面圖 | 視窗右側的 gallery 合併表和 log 改為 2D 平面圖，顯示每個人的位置，預設用 `configs/floorplan.yaml`；**只在 `--gallery shared` 時有效**，兩台看到的同一人會合成一點。實心點：看得到腳；空心圈：兩台方向的交點；虛線：只知道方向。`--layout portrait` 時在下方；`--layout cameras` 沒有合併畫面，才另開視窗。目前的標定是用 2026-12-29 的影片做的（51_203 在 12 月中被碰動過，更早的影片位置可能略有偏差） |
| `--no-show` | 不開視窗 | 只跑處理和統計，常用來量測 |
| `--save` | 把畫面錄成影片 | `--save out.mp4`（每支攝影機一個檔） |
| `--backend` | 讀取後端（AMD 主機） | `opencv` 或 `gstreamer` |

## 3. 系統架構

```
cam1（RTSP / 影片）──▶ 解碼（只保留最新一幀）──┐
cam2（RTSP / 影片）──▶ 解碼（只保留最新一幀）──┤
                                               ▼
                         ┌──────── 每支攝影機各自一份 ────────┐
                         │ 1. YOLO 偵測（模型所有攝影機共用） │
                         │ 2. ByteTrack 追蹤                   │
                         │ 3. Re-ID 抽外觀特徵（模型共用）     │
                         │ 4. Gallery 維持人物 ID              │
                         └───────────────┬─────────────────────┘
                                         ▼
               顯示（opencv / kmssink / wayland）、Cupola 推送
                                         │ shared 模式
                                         ▼
               Global gallery service（HTTP，跨攝影機 global ID）
```

處理是流水線進行的：解碼、NPU 偵測、追蹤 + Re-ID 在不同執行緒同時處理不同幀。處理不及的幀會直接丟掉，維持即時。

| 子模組 | AMD 主機 | Genio 720 | NT98800 |
|---|---|---|---|
| 解碼 | OpenCV / GStreamer | GStreamer（NNStreamer） | GStreamer 硬體解碼（v4l2h264dec），zero-copy |
| 偵測 | yolo26m，Ultralytics，GPU FP16 | yolov8s `.dla`，APU INT8 | yolo26s `.bin`，NPU INT8 |
| 追蹤 | ByteTrack（Kalman filter + IoU 配對，純演算法、不用模型，CPU） | 同左 | 同左 |
| Re-ID | NVIDIA TAO ReIdentificationNet（ResNet50，Market-1501），onnxruntime CPU | 同一模型，APU FP16，每人約 7 ms | 同一模型編成 NPU `.bin`，INT8，每人約 1.5 ms |
| Gallery | per-camera 或 shared（見第 4、5 節） | 同左 | 同左 |

偵測輸入都是 1920×960，只保留 person 類別。Re-ID 把人裁成 128×256，輸出 256 維特徵（L2 正規化）。

```
main.py                    # 進入點
configs/                   # amd.yaml / genio720.yaml / nt98800.yaml
person_pipeline/           # 共用核心：pipeline、camera、tracker、reid、gallery、gallery_service、visualizer …
  backends/                # 平台專屬：genio.py（NNStreamer + .dla）、nt98800.py（v4l2 + libnvtnpu）
native/nt98800/            # NT98800 NPU C 函式庫 libnvtnpu.so
model_conversion/nt98800/  # ONNX → NT98800 .bin 轉換腳本
scripts/                   # run_nt98800.sh、setup_nt98800.sh、deploy_genio.sh
docs/                      # 讀碼導覽、gallery 流程
```

## 4. Shared gallery（global ID）

目標：同一個人在每支攝影機都拿到同一個 global ID（畫面上顯示 `G001`、`G002`…）。

### 演算法概念（gallery service：reid-heatmap 的 `multi-cam serve`，Tony 負責）

1. **每支攝影機照常追蹤**：pipeline 每 1/3 秒（一個 tick）把每支攝影機畫面上每條 track 的
   `camera_id`、`track_id`、`person_id`、框和 256 維 Re-ID 特徵打包成一批，送給 service。
2. **service 以 (camera_id, track_id) 為單位**累積每條 track 的特徵。每收到一批，就把所有單位重新分群：
   算兩兩之間的相似度（外觀特徵，加上平面圖與攝影機視野重疊等場地資訊的限制），再做有限制的分群。
3. **ID 保持穩定**：分群結果對應回已經發出去的 global ID。新出現的 track 先拿一個暫時的 ID；
   之後發現兩個 ID 是同一人就**合併**，發現一個 ID 混了不同人就**拆開**。
4. **pipeline 不等 service**：送資料和收回應都在背景執行緒，回應回來前那個人先顯示為未識別。

另外有程式內建的簡易 shared gallery（`--gallery-service none`）：所有攝影機共用一個 gallery，
這支攝影機已看過的人用 `match_threshold`（0.65），只在別支攝影機出現過的人要達到更嚴格的 `cross_camera_threshold`（0.80）。

### 實作框架

| 項目 | 內容 |
|---|---|
| 通訊 | HTTP + JSON：`POST /track_updates`、`GET /mapping`、`POST /reset`、`GET /health`（port 8765） |
| service | Python（`http.server`、numpy、scipy、pydantic），獨立 process，和 pipeline 不搶 Python GIL |
| 包裝 | Docker；三個平台都已部署 |
| pipeline 端 | `person_pipeline/gallery_service.py`（背景執行緒批次送出） |

| 平台 | Docker | Service image | 備註 |
|---|---|---|---|
| AMD 主機 | 已安裝 | reid-heatmap 原本的 `docker compose up -d service`（amd64，約 2.9 GB） | |
| NT98800 | 系統內建（`docker.io` 29.1.3） | 精簡 arm64 image（約 600 MB，不含 torch / OpenCV / postgres） | 核心沒有 iptables raw table，容器要用 `--network host` |
| Genio 720 | 手動安裝官方靜態執行檔（29.10.1），systemd 開機啟動 | 同 NT98800 | 同上；重燒 Yocto 系統映像後要重裝 docker |

NT98800 / Genio 的精簡 image（`docker/Dockerfile.serve`，放在板子上的 reid-heatmap 資料夾）：

```dockerfile
FROM python:3.14-slim
WORKDIR /workspace
RUN pip install --no-cache-dir tzdata
COPY packages/tracklet_schema/pyproject.toml packages/tracklet_schema/
COPY packages/multi_cam/pyproject.toml packages/multi_cam/
COPY packages/tracklet_schema/src packages/tracklet_schema/src
COPY packages/multi_cam/src packages/multi_cam/src
RUN pip install --no-cache-dir -e packages/tracklet_schema -e packages/multi_cam
```

```bash
# 在板子上（NT98800：/root/reid-heatmap；Genio：/py/reid-heatmap）
docker build --network host -t reid-heatmap-serve-arm64 -f docker/Dockerfile.serve .
docker run -d --name reid-gallery-service --network host --restart unless-stopped \
    -v $PWD:/workspace -w /workspace reid-heatmap-serve-arm64 \
    multi-cam serve --host 0.0.0.0 --port 8765 --site config/site/floorplan.json --verbose
curl http://127.0.0.1:8765/health          # {"ok": true, "backend": "multi_cam"}
```

## 5. Separated gallery（per-camera ID）

預設模式（`--gallery per_camera`）。每支攝影機各自一個 gallery，ID 從 1 開始編號，同一個人在不同攝影機的 ID 不一定相同。

追蹤器的 track ID 只能維持短期，人被擋住或離開再回來就會換新的 track ID。Gallery 把 track ID 對應到長期的 person ID：

1. **已綁定的 track**：沿用 person ID，新特徵加入這個人的特徵庫（每人最多 20 筆，超過丟最舊的）。
2. **新的 track**：和「目前不在畫面上」的每個人比 cosine 相似度，最高分 ≥ `match_threshold`（0.65）就沿用那個人的 ID，
   否則建立新的人。多個新 track 同時出現時，從相似度最高的組合開始分配，一個人只分給一個 track。
3. **例外**：某人目前的框大部分落在新 track 的框裡（或反過來），視為同一人。處理「隔板後的上半身框和新出現的全身框」同時存在的情況。
4. **過期**：track 超過 `track_timeout_s`（5 秒）沒出現就解除綁定；人超過 `identity_ttl_s`（600 秒）沒出現就從 gallery 移除。

Re-ID 不是每幀每人都抽：新 track 一定抽；已有 ID 的人每 `update_interval`（5）幀才重抽一次，
而且只抽「乾淨」的框（夠大、分數夠高、沒和別人重疊）。shared 模式改成每 1/3 秒把所有人一起重抽，所以 Re-ID 工作量較大。

## 6. 測試數據

### 偵測準確度（AP50 / AP50:95）

6 部 3840×1920、30 fps 的測試影片（At_Least_1_Minute 4 部 + Sample 2 部），每 5 幀取 1 幀（共 2,880 幀、10,168 個 GT 框），
只算 person。GT 是人工確認過的 `groundtruth/<影片>/gt/gt.txt`，計分用 `ultralytics_yolo_test/groundtruth/eval_map.py`。
AP50 = 框和 GT 重疊 ≥ 50% 算找到；AP50:95 = 重疊門檻 50%～95% 的平均，分數越高框越貼。

| 影片（攝影機） | AMD<br>yolo26m | Genio<br>yolov8s FP32 | Genio<br>yolov8s INT8 | NT98800<br>yolo26s INT8 |
|---|---|---|---|---|
| 170042（51_203） | 0.874 / 0.778 | 0.898 / 0.734 | 0.903 / 0.732 | 0.903 / 0.717 |
| 170225（51_203） | 0.931 / 0.881 | 0.926 / 0.837 | 0.934 / 0.840 | 0.959 / 0.824 |
| 170042（51_205） | 0.977 / 0.789 | 0.879 / 0.527 | 0.895 / 0.533 | 0.937 / 0.625 |
| 170225（51_205） | 0.968 / 0.773 | 0.921 / 0.559 | 0.919 / 0.573 | 0.899 / 0.586 |
| 184542（51_203） | 0.985 / 0.887 | 0.979 / 0.843 | 0.980 / 0.836 | 0.964 / 0.793 |
| 184542（51_205） | 0.962 / 0.853 | 0.938 / 0.762 | 0.937 / 0.761 | 0.946 / 0.743 |
| **6 部合併** | **0.913 / 0.800** | **0.904 / 0.697** | **0.911 / 0.703** | **0.914 / 0.703** |

（每格是 AP50 / AP50:95；輸入都是 1920×960；INT8 用同一組 100 張校正幀；NMS IoU 0.7。）

NT98800 微調模型（同樣的評估方式，6 部合併）：

| 模型 | 說明 | AP50 | AP50:95 | Precision | Recall |
|---|---|---|---|---|---|
| yolo26s | COCO 預訓練 | 0.914 | 0.703 | 0.901 | 0.696 |
| v26_neg10 | 自有資料集（含 10% 負樣本）微調全部層 | 0.923 | 0.623 | 0.959 | 0.693 |
| v26_neg10_freeze5 | 同上，凍結前 5 層 | 0.920 | 0.658 | 0.960 | 0.690 |

（Precision / Recall 在 conf 0.55。）

### 執行速度

兩支攝影機同時跑、影片 30 fps（AMD 那列是 29 fps）、per-camera ID，畫面中約 7～13 人：

| 平台 | 測試影片 / 顯示 | fps（每支攝影機） | 每秒丟幀 | latency | detect | reid（每幀合計） |
|---|---|---|---|---|---|---|
| NT98800 | 170042，wayland | **21～22** | 約 8 | 約 61 ms | 約 36 ms | 2～6 ms |
| Genio 720 | 170042，opencv | **4～5** | 約 24 | 約 340 ms | 約 210 ms | 40～60 ms |
| AMD 主機（RX 9070 XT） | 153342，兩個視窗 | 約 13 | — | 60～80 ms | 約 30 ms（兩支一起） | 4～12 ms |

開啟 global ID（gallery service 跑在同一台板子上，`--no-show`，170042）：

| 平台 | fps（每支攝影機） | latency | 說明 |
|---|---|---|---|
| NT98800 | 約 25 | 約 51 ms | Re-ID 每人 1.5 ms，重抽次數變多也幾乎沒影響 |
| Genio 720 | 約 2 | 600～900 ms | Re-ID 每人 7 ms，又和 YOLO 共用同一顆 APU，reid 增加到每幀 160～240 ms |

數字怎麼看：

- **fps** = 每秒實際處理完（偵測 + 追蹤 + Re-ID + gallery）的幀數，直接數出來的，不是 1000 ÷ latency。
  處理是流水線進行的，所以 fps 可以大於 1000 ÷ latency。驗算：fps + 每秒丟幀 ≈ 30（影片幀率）。
- **latency** = 一幀從開始處理到出結果的平均時間。
- **`--no-show` 的數字比開著畫面高**（主執行緒不用畫圖），不能和開畫面的數字直接比較。

**注意：以上是開發階段的量測（commit `2287c26`），不是最終效能。** 換偵測模型、調整追蹤 / Re-ID 演算法、
畫面中人數變多、換顯示方式或加上錄影，fps 都可能改變。
