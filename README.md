# Nhóm 9 — Giám sát an toàn công trường

YOLOv8m M1 (6 lớp) + ByteTrack + RuleEngine + SQLite + Telegram + FastAPI.

## Cài đặt
```bash
cd Nhom9_Tuan01_Skeleton
pip install -r requirements.txt
```

## 1. Chuẩn hoá nhãn M1 (6 lớp)
```bash
python tools/prepare_m1.py \
  --src-hardhat /path/to/Hard_Hat_Workers \
  --src-site    /path/to/Construction_Site_Safety \
  --out data/m1 --train-ratio 0.7 --val-ratio 0.2 --seed 42
```
`0 person | 1 helmet | 2 no_helmet | 3 vest | 4 no_vest | 5 machinery`

## 2. Augmentation thời tiết
```bash
python tools/augment_weather.py --src data/m1/train --out data/m1/train
```

## 3. Trích keypoint M2
```bash
python tools/extract_pose.py --video /path/to/video.mp4 --out data/m2/sample.npz --preview
```

## 4. Test
```bash
pytest -q
```

## 5. Pipeline
```bash
python src/pipeline/stream.py --mock
python src/pipeline/stream.py --reset-db --source data/13002132_3840_2160_30fps.mp4 --detector results_m1/runs/detect/train-2/weights/best.pt
```
Windows cmd: viết trên 1 dòng (hoặc xuống dòng bằng `^`, không dùng `\`).

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--source` | `0` | `0` = webcam, hoặc đường dẫn MP4/RTSP |
| `--detector` | rỗng | `best.pt` M1; rỗng = không inference |
| `--mock` | tắt | chạy 90 frame giả, không cần model |
| `--config` | `configs/safety.yaml` | file ngưỡng/vùng cấm (`configs/safety_demo.yaml` = vùng cấm giả định cho clip demo) |
| `--imgsz` | `640` | kích thước resize + inference (640 khớp lúc train) |
| `--device` | rỗng | rỗng = GPU nếu có, `cpu`, `0`... |
| `--out-dir` | `logs` | nơi ghi `events.db` + `evidence/` |
| `--reset-db` | tắt | xoá DB **và** ảnh evidence cũ trước khi chạy |
| `--telegram-token/--telegram-chat` | rỗng | rỗng = in `[TELEGRAM MOCK]` |
| `--m2` | `off` | nhánh té ngã: `off` (hành vi cũ) / `mock` / `heuristic` / `tcn` (xem mục 5.1) |
| `--m2-weights`, `--pose-model`, `--m2-every` | rỗng, `yolov8m-pose.pt`, `0` | cho `--m2 tcn`: `best_tcn_m2.pt`, model pose, chạy pose mỗi K frame (0 = lấy `m2.every` trong YAML) |
| `--save-video` | rỗng | ghi video overlay (bbox, ID, vi phạm đang active) ra `.mp4` để dashboard phát lại |

Log cuối in `FPS`, `new_events` và thời gian `decode+resize` / `inference` (ms/frame) để biết nút thắt.

Ảnh evidence `logs/evidence/<loại>_<track_id>_<frame>.jpg`: box đỏ dày = người vi phạm, box mỏng + nhãn = mọi detection M1. Cùng ID nhiều vi phạm trong cùng frame được gộp, ví dụ `no_helmet-no_vest_4_000120.jpg`.

### 5.1 Nhánh M2 (té ngã)
```bash
python src/pipeline/stream.py --mock --m2 mock                 # kiểm tra luồng, 1 event fall ở frame 36 (đếm từ 0)
python src/pipeline/stream.py --source V.mp4 --detector best.pt --m2 heuristic
python src/pipeline/stream.py --source V.mp4 --detector best.pt --m2 tcn --m2-weights models/m2/best_tcn_m2.pt --m2-every 2
```
Luồng: detection M1 -> `engine.track` (tracker chạy đúng 1 lần/frame) -> pose mỗi K frame -> ghép pose với track theo IoU -> `PoseBuffer` 30 frame -> bộ phân loại -> `fall_probs` -> `engine.step(tracks=...)`. Cấu hình ở khối `m2:` của YAML.
- `mock`: xác suất cố định (`m2.mock_prob`), chỉ để kiểm tra luồng. `heuristic`: w/h bbox trung bình 5 frame cuối > `heuristic_wh`, không cần pose/torch (baseline, dễ báo nhầm khi ngồi xổm/bị che). `tcn`: TCN của Năng, cần `best_tcn_m2.pt` + `scaler.npz` cùng thư mục (và `m2_config.yaml` tuỳ chọn); torch chỉ được nạp lúc đó.
- Đặc trưng 37 chiều theo `m2_features.py` của Năng (`src/models/fall_features.py`). CHƯA có file mẫu + output kỳ vọng từ Năng để so khớp số. Trạng thái TCN đầu-cuối: đã nạp được weights của Năng (`best_tcn_m2.pt` + `scaler.npz`) và chạy qua pipeline, nhưng CHƯA kiểm trên Kaggle và CHƯA kiểm trên video công trường. Mô hình train trên UR Fall/Le2i (trong nhà): camera công trường xa/cao có thể làm recall thấp.
- Frame không chạy pose (khi `--m2-every` > 1) dùng lại pose gần nhất.

### 5.2 Đo FPS
```bash
python tools/bench_fps.py --source V.mp4 --detector best.pt --modes m1,m1_track,full --m2 heuristic --label "Laptop T1000" --out-csv reports/fps_tuan08.csv --out-md reports/bang_fps_tuan08.md
python tools/bench_fps.py --source V.mp4 --detector best.pt --m2 heuristic --modes full --two-streams --out-csv reports/fps_tuan08.csv --out-md reports/bang_fps_tuan08.md
```
Mỗi lần chạy NỐI THÊM dòng vào CSV và dựng lại bảng markdown. `--mock` chỉ kiểm tra script (dòng gpu `n/a (mock)` không phải số đo). Kết quả: `reports/bang_fps_tuan08.md`.

## 6. API và dashboard
```bash
uvicorn src.api.app:app --port 8000
# mở http://localhost:8000/  (dashboard)   |   /docs
# /health /events /events/count /stats /sources /evidence/{file} /videos /videos/{file} /ws/events
```
- `/events?vtype=&source=&since=&until=&after_id=&limit=`: `since/until` là epoch giây; `after_id` trả id > N theo id tăng. Mỗi event có `image_url`.
- `/stats`: `{"total", "by_type", "sources"}` (event gộp `a+b` tính cho cả a và b).
- `WS /ws/events[?after_id=N]`: đẩy event mới (poll DB mỗi 0.5 s). Dashboard tự chuyển sang poll `/events?after_id=` nếu WS lỗi.
- Video phát lại: chạy pipeline với `--out-dir logs --save-video logs/videos/<tên>.mp4`; dashboard liệt kê `logs/videos/` và tua tới `video_time_sec` khi bấm vào event. Không có xem trực tiếp (live). Codec: ưu tiên H.264 (`avc1`), nếu OpenCV không có thì `mp4v` (trình duyệt có thể không phát được; cần chuyển bằng ffmpeg).
- DB dùng WAL (pipeline ghi, API đọc cùng lúc); `--reset-db` xoá cả `-wal`/`-shm`. Không có xác thực (ngoài phạm vi).

Nếu pipeline chạy với `--out-dir` khác `logs`, đặt biến môi trường `SAFETY_LOG_DIR` cùng đường dẫn trước khi chạy uvicorn.

## 7. Tầng luật (`configs/safety.yaml`)
- **PPE:** mũ xét trong 1/3 trên bbox người, áo xét vùng thân (1/6 → 2/3 chiều cao). Mỗi detection đạt `ppe_conf` (0.50) chỉ gán cho một người: ưu tiên vùng chứa nhiều bbox PPE nhất, rồi xét khoảng cách chuẩn hóa tới tâm vùng. Nếu hai người không phân biệt được thì bỏ qua detection đó. Sau khi ghép, mỗi cặp helmet/no_helmet và vest/no_vest lấy detection conf cao nhất (hòa thì ưu tiên lớp tuân thủ).
- **Vùng cấm:** điểm chân (giữa cạnh dưới bbox) nằm trong polygon `zones.forbidden`, và person conf ≥ `zone_person_conf` (0.50) để loại móc cẩu/vật nhỏ bị nhận nhầm thành người.
- **Máy móc:** khoảng cách chân người → **cạnh** bbox máy gần nhất < `machinery_k` × chiều cao bbox người (k=0.5; người xa có ngưỡng nhỏ hơn). Bbox người nằm ≥ `cabin_overlap` (0.8) trong bbox máy bị coi là ngồi trong cabin, bỏ qua.
- **Té ngã:** `RuleEngine.step(..., fall_probs={track_id: p})` — báo khi p > `fall_conf` (0.70) đủ `fall_frames` (8) frame. Chưa có M2 thì không truyền `fall_probs`, nhánh này tắt.
- **Xác nhận + cooldown:** PPE/vùng/máy cần `ppe_frames` (15) frame liên tiếp; cùng (ID, loại) không báo lại trong `cooldown_sec` (60 s). Số frame cooldown tính theo FPS thật của video.
- **Gộp sự kiện khi tracker đổi ID:** nếu cùng loại vi phạm đã báo cho một track vừa biến mất, cách ≤ `dedup_sec` (3 s) và bbox chồng IoU ≥ `dedup_iou` (0.20) thì không báo lại.

## 8. Đánh giá sự kiện, quét tham số, demo một lệnh
```bash
# demo một lệnh (mock): scripts/run_demo.sh   |   scripts\run_demo.bat
# thật: scripts/run_demo.sh VIDEO.mp4 best.pt  (ghi logs_demo/dets.jsonl để quét tham số)
python tools/eval_events.py --db logs_demo/events.db --gt data/gt_events/<clip>.csv --clip <clip> --source <tên video> --fps 30 --n-frames <N>
python tools/sweep_rules.py --dets logs_demo/dets.jsonl --gt data/gt_events/<clip>.csv --clip <clip> --ppe-frames 5,10,15,25 --ppe-conf 0.3,0.5,0.7 --out-csv logs_demo/sweep.csv --plot logs_demo/recall_far.png
```
Mỗi lần chạy `stream.py` ghi `<out-dir>/run_meta.json` (commit, config, GPU, imgsz, FPS). Bảng `events` có thêm cột `source`, `video_time_sec` (DB cũ tự migrate). Định dạng ground-truth: `data/gt_events/README.md` (chưa có nhãn thật).

## 9. Chạy trên Kaggle
Xem [reports/huong_dan_kaggle.md](reports/huong_dan_kaggle.md): upload `best.pt` + video thành Kaggle Dataset, `git clone` repo, chạy với `--out-dir /kaggle/working/logs`.

## Trạng thái
- M1: train xong, chạy được trong pipeline. Validation: P 0.9051 / R 0.8053 / mAP50 0.8668 / mAP50-95 0.6325.
- M2 (té ngã): đã nối vào pipeline (`--m2`), chạy được bằng mock/heuristic; TCN của Năng (`best_tcn_m2.pt`) đã nạp được weights qua adapter, chưa kiểm trên Kaggle/video công trường, chưa có số P/R cho fall.
- Hạn chế: pose chạy trên frame đã ép vuông sz×sz (méo tỉ lệ, chưa kiểm so với lúc train), và video overlay (`--save-video`) được ghi ở kích thước vuông đó, không phải kích thước gốc.
- Tracker `src/tracking/bytetrack.py` dùng Kalman và ghép IoU toàn cục: ưu tiên giữ nhiều ID hợp lệ nhất, sau đó mới tối đa tổng IoU. Đây không phải ByteTrack gốc và không nhận diện lại theo ngoại hình; che khuất lâu hoặc bbox trùng vẫn có thể làm đổi ID.
- Luật `machinery` đã thêm loại trừ cabin (bbox người nằm >= `cabin_overlap` trong bbox máy thì bỏ qua), CHƯA đo lại trên clip thật; người đứng trước máy lớn có thể bị bỏ sót.
- Khoá cũ `machinery_distance` trong config bị bỏ qua; dùng `machinery_k` (và `cabin_overlap`).
- Luật `no_helmet`/`machinery` mới chạy ra sự kiện, chưa kiểm chứng đúng ngữ cảnh (clip máy xúc chỉ có người ngồi trong cabin). Clip 1:36 trên laptop: 14 → 11 sự kiện sau khi thêm lọc vùng cấm + gộp sự kiện (xem tay, 1 clip).
- Quy ước đếm trùng khi đánh giá: một vi phạm kéo dài hơn cooldown (60 s) sinh thêm event, và event thứ hai trên cùng GT bị tính là dương tính giả (FP). Không có `--source`, `eval_events.py` tính mọi event trong DB (có in cảnh báo).
- Lỗi đã biết: vest phản quang màu nhạt bị báo `no_vest`.
- Chưa có số FAR/h / Precision–Recall trên video thật; event demo chưa được kiểm tay hết.
- FPS phụ thuộc máy: luôn ghi kèm GPU khi báo cáo.

## Lưu ý
`best.pt`, `*.mp4`, `logs/`, `results_m1/` không push (đã có trong `.gitignore`), cũng như các thư mục `logs_*/`.
