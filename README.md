# SafetyMonitoring — Giám sát an toàn công trường

Đồ án Học máy nâng cao của Nhóm 9. Ứng dụng phân tích video công trường, theo dõi từng người và ghi nhận các dấu hiệu thiếu mũ, thiếu áo phản quang, té ngã, đứng gần máy móc hoặc đi vào vùng cấm đã cấu hình. Người xem có thể mở ảnh minh chứng và tua video tới từng cảnh báo.

## Chạy nhanh trên máy cá nhân

Dùng Python 3.12. Nếu cần GPU, chọn bản [PyTorch](https://pytorch.org/get-started/locally/) phù hợp với CUDA trước khi cài các thư viện còn lại.

```bash
git clone https://github.com/nguyenvudung365-commits/SafetyMonitoring.git
cd SafetyMonitoring
python -m venv .venv
```

Kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1` trên PowerShell, `.venv\Scripts\activate.bat` trên CMD hoặc `source .venv/bin/activate` trên Linux/macOS. Chạy các lệnh tiếp theo từ thư mục gốc của repo.

```bash
python -m pip install -r requirements.txt
python src/pipeline/stream.py --mock --m2 mock --out-dir logs_mock
```

Lệnh thử chạy 90 khung hình giả lập, tạo cảnh báo ngã ở khung 36 và ghi `logs_mock/events.db`. Chế độ này không cần trọng số và không gửi Telegram.

### Chuẩn bị mô hình cho web demo

| Thành phần | Đường dẫn mặc định | Biến môi trường |
|---|---|---|
| M1 — YOLOv8m, 6 lớp | `results_m1/runs/detect/train-2/weights/best.pt` từ lần huấn luyện M1 | `SAFETY_M1_WEIGHTS` |
| YOLO Pose — hộp người và 17 khớp | [`yolov8m-pose.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-pose.pt) | `SAFETY_POSE_WEIGHTS` |
| M3 — TrackTrack và ReID | [`yolo26n-reid.onnx`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-reid.onnx) | `SAFETY_M3_WEIGHTS` |
| M2 — TCN nhận biết té ngã | `weights/m2/best_tcn_m2.pt` cùng `scaler.npz` và `m2_config.yaml` | `SAFETY_M2_WEIGHTS` |

Tải cả ba tệp của [bản phát hành M2](https://github.com/nguyenvudung365-commits/SafetyMonitoring/releases/tag/m2-tcn-2026-12-12) vào `weights/m2/`. Với M1, dùng trọng số sáu lớp của nhóm hoặc tự huấn luyện theo mục 1–2. Tải Pose và ReID từ các liên kết trong bảng vào thư mục gốc của repo. Nếu lưu ở nơi khác, đặt biến môi trường tương ứng trỏ tới **tệp trọng số** trước khi khởi động web; `scaler.npz` phải nằm cạnh trọng số M2.

```bash
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Mở [Phân tích video](http://127.0.0.1:8000/demo) để chọn tệp hoặc quay webcam. Mở [Nhật ký](http://127.0.0.1:8000/dashboard) để xem lại kết quả. Bản clone mới chưa có video mẫu; xem [cách thêm mẫu](#video-mẫu-và-lịch-sử).

## Luồng xử lý

1. **M1 và Pose** chạy riêng. M1 phát hiện người, trang bị và máy móc. Khi Pose chạy mỗi khung hình, hệ thống có thể bổ sung hộp người mà M1 bỏ sót sau khi kiểm tra trùng.
2. **M3** chạy một lần trên danh sách hộp người đã ghép. TrackTrack dùng vị trí và đặc trưng ngoại hình từ ReID để duy trì ID trong từng video.
3. **M2** nhận chuỗi tư thế theo từng ID. TCN dùng 30 khung hình, mỗi khung có 37 đặc trưng. Cấu hình mặc định cần ít nhất 21 khung có tư thế hợp lệ.
4. **Tầng luật** xác nhận vi phạm qua nhiều khung hình, gộp cảnh báo trùng, lưu sự kiện vào SQLite và lưu ảnh minh chứng. Telegram là tùy chọn.

## 1. Chuẩn hoá nhãn M1 (6 lớp)
```bash
python tools/prepare_m1.py \
  --src-hardhat /path/to/Hard_Hat_Workers \
  --src-site    /path/to/Construction_Site_Safety \
  --out data/m1 --train-ratio 0.7 --val-ratio 0.2 --seed 42
```
`0 person | 1 helmet | 2 no_helmet | 3 vest | 4 no_vest | 5 machinery`

Hai nguồn là Hard Hat Workers v11 và Construction Site Safety v25. `prepare_m1.py` quy đổi mã theo tên lớp, bỏ `Mask`, `NO-Mask`, `Safety Cone` và gom các biến thể có cùng phần tên trước `.rf.` vào một nhóm trước khi chia. Lưu danh sách tệp của từng tập để tái lập thí nghiệm: cùng seed vẫn có thể cho kết quả khác nếu thứ tự duyệt tệp thay đổi.

## 2. Tăng cường thời tiết và huấn luyện M1
```bash
python tools/augment_weather.py --images data/m1/train/images --labels data/m1/train/labels --seed 42
```

Bước này tùy chọn, chỉ áp dụng cho `train`. Mỗi ảnh được thêm một biến thể mưa, sương hoặc bụi; tọa độ hộp giữ nguyên. [Thống kê khâu chuẩn bị](reports/data_distribution.md) ghi 27.450 ảnh train sau tăng cường. Hai lượt Full và Freeze 10 trên Kaggle dùng 13.717 ảnh train, 3.892 ảnh validation và 1.994 ảnh test.

### Huấn luyện và so sánh M1

Cần dataset YOLO 6 lớp đã chia `train`, `val`, `test`, mỗi tập có `images/` và `labels/`, cạnh `data/m1/data.yaml`. Dùng bản dataset đã chuẩn bị sẵn hoặc tạo vào thư mục mới theo mục 1; không chia lại đè lên dataset gốc. Các video công trường chưa gán bbox không thay thế dataset train.

Ví dụ huấn luyện từ trọng số YOLOv8m có sẵn, sau đó chấm tập test đã cố định. Điều chỉnh `batch` theo bộ nhớ GPU. Nếu thư mục kết quả đã tồn tại, kiểm tra đường dẫn thực tế mà Ultralytics in ra.

```bash
yolo detect train model=yolov8m.pt data=data/m1/data.yaml epochs=50 imgsz=640 batch=16 seed=42 project=results_m1 name=m1_full
yolo detect val model=results_m1/m1_full/weights/best.pt data=data/m1/data.yaml split=test imgsz=640
```

Để dùng kết quả này trên web, đặt `SAFETY_M1_WEIGHTS` trỏ đến `results_m1/m1_full/weights/best.pt`. Để đối chứng Freeze 10, giữ nguyên dữ liệu và tham số, thêm `freeze=10` và đổi tên lượt chạy.

Ví dụ tinh chỉnh tiếp từ checkpoint cũ (GPU cục bộ, batch nhỏ). Lưu vào lượt chạy riêng để giữ checkpoint đang dùng:

```bash
yolo detect train model=results_m1/runs/detect/train-2/weights/best.pt data=data/m1/data.yaml epochs=20 imgsz=640 batch=2 workers=0 device=0 optimizer=AdamW lr0=0.0005 close_mosaic=5 seed=42 project=results_m1 name=m1_candidate
yolo detect val model=results_m1/runs/detect/train-2/weights/best.pt data=data/m1/data.yaml split=test imgsz=640 batch=2 device=0 project=results_m1 name=eval_baseline
yolo detect val model=results_m1/m1_candidate/weights/best.pt data=data/m1/data.yaml split=test imgsz=640 batch=2 device=0 project=results_m1 name=eval_candidate
```

Chỉnh mô hình trên `val`, chỉ dùng `test` đã khóa để so cuối; đối chiếu mAP50–95 và chỉ số từng lớp, nhất là `no_vest`, `no_helmet`, `machinery`. Trên video có nhãn sự kiện, đo thêm Precision/Recall, FAR/h và FPS trước khi thay checkpoint cũ. Nếu bổ sung ảnh từ video, giữ các frame cùng clip/camera trong cùng tập để tránh rò rỉ.

## 3. Trích keypoint M2
```bash
python tools/extract_pose.py --video /path/to/video.mp4 --out data/m2/sample.npz --preview
```

## 4. Kiểm thử
```bash
python -m pytest -q
```

Kiểm thử `test_tcn_real_if_weights_present` tìm gói M2 trong `models/m2/` theo cấu hình CLI. Nếu chỉ đặt trọng số ở `weights/m2/` cho web, pytest sẽ bỏ qua phép thử này.

## 5. Pipeline
```bash
python src/pipeline/stream.py --mock
python src/pipeline/stream.py --source VIDEO.mp4 --detector results_m1/runs/detect/train-2/weights/best.pt --m2 tcn --m2-weights weights/m2/best_tcn_m2.pt --m3 reid --save-video logs/videos/VIDEO.mp4
```
Thay `VIDEO.mp4` bằng video cần xử lý. Đặt tên tệp kết quả theo tên video gốc để nhật ký tìm được video tương ứng. Trên Windows CMD, viết lệnh trên một dòng hoặc dùng `^` để xuống dòng.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--source` | `0` | `0` = webcam, hoặc đường dẫn MP4/RTSP |
| `--detector` | rỗng | `best.pt` M1; rỗng = không inference |
| `--mock` | tắt | chạy 90 frame giả, không cần model |
| `--config` | `configs/safety.yaml` | file ngưỡng/vùng cấm (`configs/safety_demo.yaml` = vùng cấm giả định cho clip demo) |
| `--imgsz` | `640` | kích thước đích YOLO |
| `--m1-preprocess` | `stretch` | `stretch`: ép vuông như bản cũ; `letterbox`: giữ tỉ lệ để chạy đối chứng. `tools/bench_fps.py` nhận cùng cờ. |
| `--device` | rỗng | rỗng = GPU nếu có, `cpu`, `0`... |
| `--out-dir` | `logs` | nơi ghi `events.db` + `evidence/` |
| `--reset-db` | tắt | xoá DB **và** ảnh evidence cũ trước khi chạy |
| `--telegram-token/--telegram-chat` | rỗng | Ưu tiên cấu hình cặp biến môi trường `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID`. Thiếu cả hai thì chỉ in `[TELEGRAM MOCK]`. |
| `--m2` | `off` | nhánh té ngã: `off` (hành vi cũ) / `mock` / `heuristic` / `tcn` (xem mục 5.1) |
| `--m2-weights`, `--pose-model`, `--m2-every` | rỗng, `yolov8m-pose.pt`, `0` | cho `--m2 tcn`: `best_tcn_m2.pt`, model pose, chạy pose mỗi K frame (0 = lấy `m2.every` trong YAML) |
| `--m3` | `reid` | TrackTrack + ReID khi chạy với M1 thật; `off` dùng tracker Kalman + IoU cũ |
| `--m3-weights` | `yolo26n-reid.onnx` | Model ReID ONNX. Tự tải model mặc định lần đầu; dùng đường dẫn file cục bộ khi chạy offline. |
| `--save-video` | rỗng | ghi video overlay (bbox, ID, trạng thái PPE và cảnh báo khác) ra `.mp4` để dashboard phát lại |

Log cuối in `FPS`, `new_events` và thời gian `decode+resize` / `inference` (ms/frame) để biết nút thắt.

Telegram: tạo bot với [@BotFather](https://t.me/BotFather), bấm **Start** trong chat riêng với bot hoặc thêm bot vào nhóm nhận cảnh báo. Đặt token và ID chat trong môi trường của tiến trình rồi chạy video thật. Khi có sự kiện, bot gửi tin nhắn và ảnh minh chứng; `--mock` và `--m2 mock` không gửi Telegram thật.

Ảnh evidence `logs/evidence/<loại>_<track_id>_<frame>.jpg`: box đỏ dày = người vi phạm, box mỏng + nhãn = mọi detection M1. Cùng ID nhiều vi phạm trong cùng frame được gộp, ví dụ `no_helmet-no_vest_4_000120.jpg`.

Trên video overlay, khung xám chỉ có nghĩa là không có vi phạm đang được hiển thị, không phải xác nhận tuân thủ. Trạng thái PPE đã xác nhận giữ tối đa 1 giây kể từ dấu hiệu vi phạm gần nhất, độc lập với cooldown; cảnh báo ngoài PPE vẫn hiển thị 3 giây khi phát sinh.

### 5.1 Nhánh M2 (té ngã)
```bash
python src/pipeline/stream.py --mock --m2 mock                 # kiểm tra luồng, 1 event fall ở frame 36 (đếm từ 0)
python src/pipeline/stream.py --source V.mp4 --detector best.pt --m2 heuristic
python src/pipeline/stream.py --source V.mp4 --detector best.pt --m2 tcn --m2-weights weights/m2/best_tcn_m2.pt --m2-every 1
```
Các tham số nằm trong khối `m2:` của [configs/safety.yaml](configs/safety.yaml). Trên dòng lệnh, truyền `--m2-weights` để dùng đúng tệp vừa tải; nếu bỏ qua, chương trình đọc `m2.tcn.weights` trong YAML.

- `mock` dùng xác suất cố định để kiểm tra luồng. `heuristic` xét tỉ lệ rộng/cao của hộp người, dễ nhầm khi người ngồi xổm hoặc bị che. `tcn` ghép tư thế với ID theo IoU, nội suy khung thiếu và chuẩn hóa đặc trưng trước khi dự đoán.
- [Mã trích đặc trưng](src/models/fall_features.py) dùng 34 tọa độ từ 17 khớp và 3 đặc trưng bổ sung. TCN được huấn luyện trên UR Fall và Le2i; góc quay xa hoặc cao ở công trường có thể làm giảm chất lượng tư thế.
- Frame không chạy pose (khi `--m2-every` > 1) dùng lại pose gần nhất.
- Khi chạy TCN với `--m2-every 1`, `m2.pose_person_conf` cho phép YOLO-pose trên ảnh gốc bổ sung người mà M1 bỏ sót. Bbox bổ sung ghi `source: pose`; các lớp PPE và máy vẫn đến từ M1. Đặt ngưỡng `0` để tắt khi đối chứng.
- Khi `m2.fall_motion_drop` khác `0`, điểm TCN cao chỉ kích hoạt bộ đếm cảnh báo nếu cửa sổ pose có người hạ xuống kèm bbox thấp đi hoặc thân nghiêng ngang. Giá trị là tỉ lệ chiều cao bbox trước khi hạ xuống; ngưỡng xác nhận liên tiếp vẫn là `temporal.fall_frames`. Giữ `0` khi cần đối chứng với bản chỉ dùng điểm TCN.

### 5.2 Đo FPS
```bash
python tools/bench_fps.py --source V.mp4 --detector best.pt --modes m1,m1_track,full --m2 heuristic --label "Laptop T1000" --out-csv reports/fps_tuan08.csv --out-md reports/bang_fps_tuan08.md
python tools/bench_fps.py --source V.mp4 --detector best.pt --m2 heuristic --modes full --two-streams --out-csv reports/fps_tuan08.csv --out-md reports/bang_fps_tuan08.md
```
Mỗi lần chạy thêm dòng vào CSV và dựng lại [bảng FPS](reports/bang_fps_tuan08.md). `--mock` chỉ dùng để kiểm tra script. `bench_fps.py` dùng bộ theo dõi Kalman + IoU; để đo tốc độ với TrackTrack và ReID, xem `run_meta.json` của lần chạy `stream.py` tương ứng.

## 6. API và dashboard

Chạy một tiến trình Uvicorn theo phần **Chạy nhanh**. Demo giới hạn truy cập trên localhost và xử lý một video mỗi lần. Các API nhật ký chưa có xác thực; chỉ sử dụng trên máy cá nhân. Xem danh sách API tại [Swagger UI](http://127.0.0.1:8000/docs).

- `/events?vtype=&source=&since=&until=&after_id=&limit=`: `since/until` là epoch giây; `after_id` trả id > N theo id tăng. Mỗi event có `image_url`.
- `/stats`: `{"total", "by_type", "sources"}` (event gộp `a+b` tính cho cả a và b).
- `WS /ws/events[?after_id=N]`: đẩy event mới (poll DB mỗi 0.5 s). Dashboard tự chuyển sang poll `/events?after_id=` nếu WS lỗi.
- Video phát lại: chạy pipeline với `--out-dir logs --save-video logs/videos/<tên>.mp4`; dashboard liệt kê `logs/videos/` và tua tới `video_time_sec` khi bấm vào event. Không có xem trực tiếp (live). Codec: ưu tiên H.264 (`avc1`), nếu OpenCV không có thì `mp4v` (trình duyệt có thể không phát được; cần chuyển bằng ffmpeg).
- SQLite dùng WAL để pipeline ghi và API đọc cùng lúc; `--reset-db` xóa cả `-wal` và `-shm`.

Nếu pipeline chạy với `--out-dir` khác `logs`, đặt biến môi trường `SAFETY_LOG_DIR` cùng đường dẫn trước khi chạy uvicorn.

### Web demo: chọn tệp hoặc quay webcam

1. Vào `/` hoặc `/demo`. Chọn video MP4, MOV, M4V, WebM, AVI tối đa 128 MB, hoặc bấm **Quay bằng webcam** và cấp quyền camera. Trình duyệt quay tối đa 60 giây, không thu âm. Bấm **Dừng quay** để xem lại.
2. Bấm **Phân tích video** để gửi clip tới máy chủ cục bộ. Web hiển thị số khung hình đã xử lý. Nếu gặp lỗi thiếu trọng số hoặc scaler, kiểm tra các đường dẫn trong bảng mô hình.
3. Khi xử lý xong, đối chiếu video gốc và video đã vẽ hộp. Bấm mốc thời gian để tua cả hai video hoặc chọn ảnh minh chứng để xem chi tiết.

Mặc định web dùng **v5**: lọc chuyển động với `fall_motion_drop: 0.12` và xác nhận ngã sau 6 khung liên tiếp. Để gửi cảnh báo thật, đặt `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID` trong môi trường chạy Uvicorn rồi bật **Gửi tin nhắn và ảnh qua Telegram**. Lượt này dùng **v4** theo `configs/safety.yaml`: tắt lọc chuyển động và xác nhận sau 8 khung. Vì vậy hai chế độ có thể cho số cảnh báo khác nhau.

### Video mẫu và lịch sử

Trong `/dashboard`, chọn **Video đã phân tích trên web** rồi bấm **Xem video gốc và cảnh báo của lượt này**. Mỗi lượt lưu riêng trong `logs/demo/<UUID không dấu gạch>/` với video, `status.json`, `events.db`, ảnh minh chứng và `pipeline.log`. Nếu đặt `SAFETY_LOG_DIR`, thư mục `demo/` nằm dưới đường dẫn đó.

Để ghim một lượt đã phân tích thành video mẫu, lấy `job_id` từ [GET /demo/jobs](http://127.0.0.1:8000/demo/jobs). Tạo `logs/demo/samples.json` theo mẫu dưới đây, thay UUID ví dụ bằng `job_id` thật rồi tải lại trang:

```json
[
  {
    "job_id": "00000000-0000-0000-0000-000000000001",
    "name": "Té ngã và PPE",
    "description": "Xem thời điểm hệ thống phát hiện ngã và cảnh báo thiếu mũ."
  }
]
```

`GET /demo/samples` chỉ trả về các lượt đã hoàn tất và còn đủ video gốc lẫn `overlay.mp4`. Khi chưa có mẫu, trang ẩn mục này. Chọn mẫu để xem lại kết quả đã lưu mà không cần chạy mô hình hoặc gửi lại Telegram.

## 7. Tầng luật (`configs/safety.yaml`)
- **PPE:** mũ xét trong 1/3 trên bbox người, áo xét vùng thân (1/6 → 2/3 chiều cao). Mỗi detection đạt `ppe_conf` (0.50) chỉ gán cho một người: ưu tiên vùng chứa nhiều bbox PPE nhất, rồi xét khoảng cách chuẩn hóa tới tâm vùng. Nếu hai người không phân biệt được thì bỏ qua detection đó. Sau khi ghép, mỗi cặp helmet/no_helmet và vest/no_vest lấy detection conf cao nhất (hòa thì ưu tiên lớp tuân thủ).
- **Vùng cấm:** `configs/safety.yaml` mặc định không đánh giá vùng cấm. Với mỗi góc camera cố định, tạo file YAML riêng, điền polygon `zones.forbidden` theo tọa độ chuẩn hóa 0–1, rồi chọn bằng `--config`. Chỉ báo khi điểm chân nằm trong polygon và person conf ≥ `zone_person_conf` (0.50). `safety_demo.yaml` chỉ là vùng giả định cho clip demo.
- **Máy móc:** chỉ xét bbox máy có conf ≥ `machinery_conf` (0.50, ngưỡng thử nghiệm). Cảnh báo khi khoảng cách từ chân người tới **cạnh** bbox máy < `machinery_k` × chiều cao bbox người (k=0.5). Bỏ qua máy đang xét nếu bbox người nằm ≥ `cabin_overlap` (0.8) trong bbox máy và chân người không vượt cạnh đáy máy.
- **Té ngã:** `RuleEngine.step(..., fall_probs={track_id: p})` — báo khi p > `fall_conf` (0.70) đủ `fall_frames` (8) frame. Chưa có M2 thì không truyền `fall_probs`, nhánh này tắt.
- **Xác nhận + cooldown:** PPE/vùng/máy cần `ppe_frames` (15) frame liên tiếp; cùng (ID, loại) không báo lại trong `cooldown_sec` (60 s). Số frame cooldown tính theo FPS thật của video.
- **Gộp sự kiện khi tracker đổi ID:** nếu cùng loại vi phạm đã báo cho một track vừa biến mất, cách ≤ `dedup_sec` (3 s) và bbox chồng IoU ≥ `dedup_iou` (0.20) thì không báo lại.

## 8. Đánh giá sự kiện, quét tham số, demo một lệnh

Hai script `run_demo` dùng `--reset-db`, xóa DB và ảnh minh chứng cũ trong `logs_demo/`. Sao lưu kết quả cần giữ trước khi chạy. Có thể dùng `scripts\run_demo.bat` trên Windows thay cho `bash scripts/run_demo.sh`.

```bash
bash scripts/run_demo.sh clip1.mp4 best.pt
python tools/eval_events.py --db logs_demo/events.db --gt data/gt_events/clip1.csv --clip clip1 --source clip1.mp4 --fps 30 --n-frames 1800
python tools/sweep_rules.py --dets logs_demo/dets.jsonl --gt data/gt_events/clip1.csv --clip clip1 --ppe-frames 5,10,15,25 --ppe-conf 0.3,0.5,0.7 --out-csv logs_demo/sweep.csv --plot logs_demo/recall_far.png
```
Ví dụ dùng clip 1.800 khung ở 30 FPS và tệp nhãn tạo theo hướng dẫn bên dưới. `--source` giới hạn sự kiện theo nguồn video; nếu bỏ qua, `eval_events.py` đọc mọi sự kiện trong DB. Mỗi sự kiện chuẩn chỉ được ghép một lần, nên cảnh báo lặp có thể bị tính là báo sai.

Để so sánh riêng ngưỡng máy, thêm `--machinery-conf 0,0.4,0.5,0.6` và giữ các ngưỡng khác cố định; `0` tái hiện cách lọc máy cũ. Nếu chưa bật `zone` cho clip, không dùng lượt chạy đó để đánh giá luật vùng cấm.

Mỗi lần chạy `stream.py` ghi `<out-dir>/run_meta.json` (commit, cấu hình, GPU, kích thước ảnh, FPS). Chạy script `run_demo` không kèm đối số để thử bằng dữ liệu giả lập.

### Đổi mốc thời gian thành nhãn theo khung hình

Tạo `times.csv` dạng UTF-8 với các cột `clip,vtype,start,end`. Thời gian có thể ghi theo giây hoặc `mm:ss`. Ví dụ `clip1,no_vest,0:12,0:40` ở 30 FPS tương ứng khung 360–1200.

```bash
python tools/gt_from_times.py times.csv --fps 30 > data/gt_events/clip1.csv
```

Dùng FPS thực của clip. Lệnh trên dùng cú pháp chuyển hướng của Bash hoặc CMD; chọn tên tệp mới để tránh ghi đè nhãn cũ. Xem [quy ước nhãn và cách ghép sự kiện](data/gt_events/README.md).

## 9. Chạy trên Kaggle
Xem [hướng dẫn chạy trên Kaggle](reports/huong_dan_kaggle.md). Giữ notebook và bộ dữ liệu chứa trọng số, video ở chế độ riêng tư. Chạy với `--out-dir /kaggle/working/logs`.

## Kết quả và giới hạn

**M1 — tập test Kaggle gồm 1.994 ảnh và 9.940 hộp.** Hai mô hình YOLOv8m được huấn luyện trong 50 epoch.

| Cấu hình | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Freeze 10 | 89,8% | 75,7% | 82,9% | 57,1% |
| Full | 91,1% | 78,1% | 84,3% | 60,6% |

**Hệ thống tích hợp v5 — 106 video trên Kaggle.** Nhóm chấm từng tác vụ theo phạm vi nhãn có sẵn:

| Tác vụ | Phạm vi | Kết quả |
|---|---|---|
| Tìm người | 750 hộp tại 498 khung của 100 clip công trường, ghép một–một với IoU ≥ 0,50 | M1 khớp 319/750 hộp; bổ sung Pose khớp 626/750 |
| Giữ ID | 523 cặp mốc của cùng người | 342 cùng ID, 20 khác ID, 161 thiếu ghép. Tỉ lệ giữ ID là 65,4% trên mọi cặp và 94,5% trên 362 cặp ghép đủ hai đầu |
| Cảnh báo ngã | 6 clip ngã dàn dựng và 9 clip đã xem hết, xác nhận không ngã | 6 cảnh báo đúng, 3 báo sai, 0 bỏ sót. Precision 66,7%, Recall 100%, F1 80,0% |

Các cặp mốc chỉ cho biết ID tại hai thời điểm. Với té ngã, nhóm tính tối đa một cảnh báo đúng mỗi ca trong khoảng từ 1 giây trước khi bắt đầu đến 3 giây sau khi kết thúc. Các cảnh báo còn lại trên 15 clip được tính là báo sai. 91 clip còn lại chưa đủ nhãn để chấm sự kiện ngã.

Áo phản quang màu nhạt có thể bị báo thiếu áo. Khi người đứng trước máy lớn, luật loại trừ cabin có thể bỏ sót vi phạm. Nhóm chưa có đủ nhãn để ước lượng tỉ lệ báo sai mỗi giờ cho mọi loại cảnh báo. Cần kiểm tra lại ngưỡng và vùng cấm theo từng góc camera.

**Dữ liệu cục bộ:** giữ video, trọng số, nhật ký, ảnh minh chứng và thông tin Telegram ngoài Git. Chỉ chia sẻ dữ liệu có quyền sử dụng.
