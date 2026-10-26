# Báo cáo cuối kỳ — Giám sát an toàn lao động trên công trường (Nhóm 9)

> Khung báo cáo. Mục nào chưa có số đo thật thì ghi "chưa đo", không điền số ước lượng.

## 1. Giới thiệu và phạm vi
Bài toán, 4 nhóm rủi ro (thiếu PPE, vùng cấm, té ngã, gần máy móc), phân công (Hoài M1, Năng M2, Duy dữ liệu, Dũng hệ thống).

## 2. Dữ liệu
Nguồn, chia train/val/test theo nhóm ảnh gốc, phân bố lớp (xem `reports/data_distribution.md`).

## 3. Mô hình
- M1: YOLOv8m 6 lớp, cấu hình huấn luyện, kết quả val (và test nếu có).
- M2: pose + TCN té ngã (trạng thái: ...).

## 4. Hệ thống
Kiến trúc pipeline (stream, tracker IoU, RuleEngine, SQLite, Telegram, FastAPI). Ngưỡng trong `configs/safety.yaml`.
Luật PPE theo conf cao nhất (không phụ thuộc thứ tự); luật máy móc đo tới cạnh bbox, ngưỡng `k * h`, loại trừ người trong cabin.

## 5. Thực nghiệm
### 5.1 Hiệu năng (FPS)
Đo bằng `tools/bench_fps.py` (900 frame, bỏ 30 frame warm-up, imgsz 640, video `yt_ToF4c00sccE.mp4`, laptop Quadro T1000 Max-Q). **TẠM – đo trên Quadro T1000 local; số chính thức đo lại trên Kaggle T4.** Chi tiết từng khâu và commit: `reports/bang_fps_tuan08.md`. Các dòng Kaggle T4: chưa đo.

| Cấu hình | GPU | FPS | ghi chú |
|---|---|---|---|
| M1 | T1000 | 16.9 | infer 49.6 ms/frame là nút thắt |
| M1 + Track | T1000 | 17.1 | track ~0.3 ms/frame (chênh so với M1 là nhiễu đo) |
| Full, M2 = heuristic | T1000 | 16.4 | luật + heuristic < 1 ms/frame |
| Full, M2 = TCN, pose mỗi frame | T1000 | 9.1 | pose YOLOv8m-pose 50.9 ms/frame |
| Full, M2 = TCN, `--m2-every 2` | T1000 | 11.6 | pose 25.8 ms/frame |
| 2 luồng (full, heuristic, 2 process) | T1000 | 9.0 + 9.0 (tổng 18.0) | GPU là điểm nghẽn, tổng gần bằng 1 luồng |
| Mọi cấu hình (M1, Track, Full, TCN, 2 luồng) | Kaggle T4 | chưa đo | chưa đo |

Nhận xét: bản chạy TCN thật CHƯA đạt mục tiêu 15 FPS trên T1000; cần thử `yolov8s-pose`, imgsz nhỏ hơn hoặc chạy trên T4. Số đo một lần trên một clip, chưa lặp lại nhiều lần.

### 5.2 Đánh giá cấp sự kiện
Số clip, tổng thời lượng, người gán GT, tolerance. Bảng P / R / FAR/h theo loại (`tools/eval_events.py`).

| Loại | TP | FP | FN | Precision | Recall | FAR/h |
|---|---|---|---|---|---|---|

### 5.3 Quét tham số luật
Đồ thị Recall–FAR theo `ppe_frames`, `ppe_conf`, `zone_person_conf`, `machinery_k` (`tools/sweep_rules.py`). Nêu rõ clip dùng để chỉnh và clip đánh giá cuối.

### 5.4 Phân tích lỗi
Trước/sau khi sửa `ppe_flags` và `machinery_violation`: số sự kiện, ví dụ ảnh evidence.

## 6. Hạn chế
- GT do nhóm tự gán, số clip ít.
- M2 / té ngã: đã tích hợp (`--m2 mock|heuristic|tcn`) nhưng TCN chưa được đánh giá cấp sự kiện trên video công trường (chưa có GT fall); mô hình train trên UR Fall/Le2i (trong nhà), dự kiến lệch miền với camera công trường; ghép pose-track bằng IoU có thể gán nhầm khi người chồng nhau; chưa có file mẫu + output kỳ vọng của Năng để so khớp số học đặc trưng 37 chiều.
- Dashboard (`/`, WebSocket `/ws/events`) chỉ phát lại video overlay đã ghi bằng `--save-video`, không xem trực tiếp; không có xác thực; Telegram vẫn là mock.
- Tracker tự viết có Kalman (không phải ByteTrack gốc); ID vẫn có thể đổi khi người đi chéo.
- Pose chạy trên frame ép vuông sz×sz và video overlay được ghi ở kích thước vuông (không phải kích thước gốc).
- Resize méo tỉ lệ khung hình (stretch) chưa kiểm so với lúc train; ảnh bị resize vuông còn làm khoảng cách theo trục x/y trong ảnh lệch so với khoảng cách thật, ảnh hưởng luật `machinery`/`zone`.
- Rủi ro luật loại trừ cabin: người đứng TRƯỚC máy lớn mà bbox nằm >= 80% trong bbox máy (`cabin_overlap`) bị coi là ngồi trong cabin và bị bỏ sót. Có thể quét `--cabin-overlap` bằng `tools/sweep_rules.py`; chưa đo trên clip thật.
- Lỗi mô hình đã biết: vest phản quang nhạt bị báo `no_vest`.

## 7. Hướng dẫn chạy lại
`pip install -r requirements.txt`, `scripts/run_demo.bat` (hoặc `.sh`), `pytest -q`. Xem README.

## 8. Tài liệu tham khảo
