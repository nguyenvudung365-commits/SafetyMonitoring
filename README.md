# Nhóm 9 — Giám sát an toàn công trường

YOLOv8m M1 (6 lớp) + TrackTrack với M3 ReID + RuleEngine + SQLite + Telegram + FastAPI.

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
python tools/augment_weather.py --images data/m1/train/images --labels data/m1/train/labels --seed 42
```

### Train lại và so sánh M1

Cần dataset YOLO 6 lớp đã chia `train`, `val`, `test`, mỗi tập có `images/` và `labels/`, cạnh `data/m1/data.yaml`. Dùng bản dataset đã chuẩn bị sẵn hoặc tạo vào thư mục mới theo mục 1; không chia lại đè lên dataset gốc. Các video công trường chưa gán bbox không thay thế dataset train.

Ví dụ fine-tune thử từ checkpoint cũ (GPU cục bộ, batch nhỏ). Lưu vào run riêng, không ghi đè checkpoint đang dùng:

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
python src/pipeline/stream.py --source V.mp4 --detector best.pt --m2 tcn --m2-weights models/m2/best_tcn_m2.pt --m2-every 2
```
Luồng: detection M1 -> `engine.track` (TrackTrack + M3 chạy đúng 1 lần/frame) -> pose mỗi K frame -> ghép pose với track theo IoU -> `PoseBuffer` 30 frame -> bộ phân loại -> `fall_probs` -> `engine.step(tracks=...)`. Cấu hình M2 ở khối `m2:` của YAML.
- `mock`: xác suất cố định (`m2.mock_prob`), chỉ để kiểm tra luồng. `heuristic`: w/h bbox trung bình 5 frame cuối > `heuristic_wh`, không cần pose/torch (baseline, dễ báo nhầm khi ngồi xổm/bị che). `tcn`: TCN của Năng, cần `best_tcn_m2.pt` + `scaler.npz` cùng thư mục (và `m2_config.yaml` tuỳ chọn); torch chỉ được nạp lúc đó.
- Đặc trưng 37 chiều theo `m2_features.py` của Năng (`src/models/fall_features.py`). CHƯA có file mẫu + output kỳ vọng từ Năng để so khớp số. Trạng thái TCN đầu-cuối: đã nạp được weights của Năng (`best_tcn_m2.pt` + `scaler.npz`) và chạy qua pipeline, nhưng CHƯA kiểm trên Kaggle và CHƯA kiểm trên video công trường. Mô hình train trên UR Fall/Le2i (trong nhà): camera công trường xa/cao có thể làm recall thấp.
- Frame không chạy pose (khi `--m2-every` > 1) dùng lại pose gần nhất.
- Khi chạy TCN với `--m2-every 1`, `m2.pose_person_conf` cho phép YOLO-pose trên ảnh gốc bổ sung người mà M1 bỏ sót. Bbox bổ sung ghi `source: pose`; các lớp PPE và máy vẫn đến từ M1. Đặt ngưỡng `0` để tắt khi đối chứng.
- Khi `m2.fall_motion_drop` khác `0`, điểm TCN cao chỉ kích hoạt bộ đếm cảnh báo nếu cửa sổ pose có người hạ xuống kèm bbox thấp đi hoặc thân nghiêng ngang. Giá trị là tỉ lệ chiều cao bbox trước khi hạ xuống; ngưỡng xác nhận liên tiếp vẫn là `temporal.fall_frames`. Giữ `0` khi cần đối chứng với bản chỉ dùng điểm TCN.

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

### Web demo: tải video và xem kết quả

Mở [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo) sau khi chạy uvicorn ở trên.
Chọn video MP4/MOV/M4V/WebM/AVI (tối đa 128 MB) để xem bản gốc, rồi bấm **Phân tích video**. Web hiển thị số khung hình đã xử lý; khi xong, hai video xuất hiện cạnh nhau. Chọn mốc cảnh báo để tua cả hai video hoặc mở ảnh minh chứng.
Chạy một tiến trình uvicorn trên localhost; mỗi lần xử lý một video. Video gốc và kết quả từng lượt nằm riêng trong `logs/demo/` (hoặc dưới `SAFETY_LOG_DIR`).

Trọng số mặc định: M1 tại `results_m1/runs/detect/train-2/weights/best.pt`; M2 tại `weights/m2/best_tcn_m2.pt` cùng `scaler.npz` và `m2_config.yaml` từ [gói M2](https://github.com/nguyenvudung365-commits/SafetyMonitoring/releases/tag/m2-tcn-2026-12-12); `yolov8m-pose.pt` và `yolo26n-reid.onnx` ở gốc repo.
Có thể đổi đường dẫn bằng `SAFETY_M1_WEIGHTS`, `SAFETY_M2_WEIGHTS`, `SAFETY_POSE_WEIGHTS`, `SAFETY_M3_WEIGHTS`.
Nếu thiếu bộ mã hóa H.264, cài `python -m pip install imageio-ffmpeg==0.6.0`.

Phân tích tại web mặc định dùng cấu hình v5 dành cho demo. Để gửi tin và ảnh thật, đặt `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID` trong môi trường chạy uvicorn, rồi bật ô **Gửi tin nhắn và ảnh qua Telegram** trước khi phân tích.
Lượt gửi Telegram giữ bộ lọc chuyển động tắt như mặc định để giảm nguy cơ bỏ sót ở góc camera cao.

## 7. Tầng luật (`configs/safety.yaml`)
- **PPE:** mũ xét trong 1/3 trên bbox người, áo xét vùng thân (1/6 → 2/3 chiều cao). Mỗi detection đạt `ppe_conf` (0.50) chỉ gán cho một người: ưu tiên vùng chứa nhiều bbox PPE nhất, rồi xét khoảng cách chuẩn hóa tới tâm vùng. Nếu hai người không phân biệt được thì bỏ qua detection đó. Sau khi ghép, mỗi cặp helmet/no_helmet và vest/no_vest lấy detection conf cao nhất (hòa thì ưu tiên lớp tuân thủ).
- **Vùng cấm:** `configs/safety.yaml` mặc định không đánh giá vùng cấm. Với mỗi góc camera cố định, tạo file YAML riêng, điền polygon `zones.forbidden` theo tọa độ chuẩn hóa 0–1, rồi chọn bằng `--config`. Chỉ báo khi điểm chân nằm trong polygon và person conf ≥ `zone_person_conf` (0.50). `safety_demo.yaml` chỉ là vùng giả định cho clip demo.
- **Máy móc:** chỉ xét bbox máy có conf ≥ `machinery_conf` (0.50, ngưỡng thử nghiệm). Cảnh báo khi khoảng cách từ chân người tới **cạnh** bbox máy < `machinery_k` × chiều cao bbox người (k=0.5). Bỏ qua máy đang xét nếu bbox người nằm ≥ `cabin_overlap` (0.8) trong bbox máy và chân người không vượt cạnh đáy máy.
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
Để so sánh riêng ngưỡng máy, thêm `--machinery-conf 0,0.4,0.5,0.6` và giữ các ngưỡng khác cố định; `0` tái hiện cách lọc máy cũ. Nếu chưa bật `zone` cho clip, không dùng lượt chạy đó để đánh giá luật vùng cấm.

Mỗi lần chạy `stream.py` ghi `<out-dir>/run_meta.json` (commit, config, GPU, imgsz, FPS). Bảng `events` có thêm cột `source`, `video_time_sec` (DB cũ tự migrate). Định dạng ground-truth: `data/gt_events/README.md` (chưa có nhãn thật).

## 9. Chạy trên Kaggle
Xem [reports/huong_dan_kaggle.md](reports/huong_dan_kaggle.md): upload `best.pt` + video thành Kaggle Dataset, `git clone` repo, chạy với `--out-dir /kaggle/working/logs`.

## Trạng thái
- M1: train xong, chạy được trong pipeline. Validation: P 0.9051 / R 0.8053 / mAP50 0.8668 / mAP50-95 0.6325.
- M2 (té ngã): đã nối vào pipeline (`--m2`), chạy được bằng mock/heuristic; TCN của Năng (`best_tcn_m2.pt`) đã nạp được weights qua adapter, chưa kiểm trên Kaggle/video công trường, chưa có số P/R cho fall.
- Với `--m1-preprocess letterbox`, M1 nhận khung hình gốc và chuẩn hóa bbox theo chiều rộng/cao gốc. Pose M2 và ảnh/video overlay vẫn dùng khung vuông như trước. Chưa chọn làm mặc định vì chưa có nhãn video để so báo sai/bỏ sót.
- `stream.py` dùng TrackTrack với M3 ReID để ghép bbox người theo chuyển động và ngoại hình trong cùng video. TrackTrack hạn chế tạo ID mới nếu bbox chồng với một track đang bám. M3 chạy qua ONNX Runtime CPU, cắt ảnh từ frame gốc và trả bbox M1 cho luật và M2. `--mock`, `tools/sweep_rules.py` và `tools/bench_fps.py` vẫn dùng tracker Kalman + IoU cũ.
- Trước khi tracking, lọc bbox `person` có IoU từ 0,60 và một bbox nằm trong bbox kia ít nhất 90%. M3 còn ưu tiên khung thấy được nhiều cơ thể hơn khi hai khung gần như cùng bề ngang, cùng mép trên và khung nhỏ nằm trong khung lớn. Hai người chồng gần như hoàn toàn vẫn có thể bị gộp nhầm.
- Luật `machinery` đã thêm loại trừ cabin (bbox người nằm >= `cabin_overlap` trong bbox máy thì bỏ qua), CHƯA đo lại trên clip thật; người đứng trước máy lớn có thể bị bỏ sót.
- Khoá cũ `machinery_distance` trong config bị bỏ qua; dùng `machinery_k` (và `cabin_overlap`).
- Luật `no_helmet`/`machinery` mới chạy ra sự kiện, chưa kiểm chứng đúng ngữ cảnh (clip máy xúc chỉ có người ngồi trong cabin). Clip 1:36 trên laptop: 14 → 11 sự kiện sau khi thêm lọc vùng cấm + gộp sự kiện (xem tay, 1 clip).
- Quy ước đếm trùng khi đánh giá: một vi phạm kéo dài hơn cooldown (60 s) sinh thêm event, và event thứ hai trên cùng GT bị tính là dương tính giả (FP). Không có `--source`, `eval_events.py` tính mọi event trong DB (có in cảnh báo).
- Lỗi đã biết: vest phản quang màu nhạt bị báo `no_vest`.
- Chưa có số FAR/h / Precision–Recall trên video thật; event demo chưa được kiểm tay hết.
- FPS phụ thuộc máy: luôn ghi kèm GPU khi báo cáo.

## Lưu ý
`best.pt`, `*.mp4`, `logs/`, `results_m1/` không push (đã có trong `.gitignore`), cũng như các thư mục `logs_*/`.
