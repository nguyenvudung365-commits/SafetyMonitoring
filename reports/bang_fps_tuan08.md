# Bảng FPS Tuần 8

**TẠM – đo trên Quadro T1000 local; số chính thức đo lại trên Kaggle T4**

Nguồn: `tools/bench_fps.py` (sinh tự động từ CSV; mỗi dòng là một lần đo thật, bỏ 30 frame warm-up, FPS = frame / tổng thời gian các khâu, không tính nạp model).

| Cấu hình | M2 | GPU | imgsz | Video | Frames | FPS | decode | infer | track | rules | pose | m2 | FPS tổng | commit | ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | off | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 16.94 | 9.48 | 49.55 | 0.0 | 0.0 | 0.0 | 0.0 |  | 18ad176ed9-dirty | Laptop Quadro T1000 |
| M1+Track | off | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 17.11 | 8.48 | 49.71 | 0.26 | 0.0 | 0.0 | 0.0 |  | 18ad176ed9-dirty | Laptop Quadro T1000 |
| Full (M1+Track+Luật+M2) | heuristic | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 16.41 | 9.98 | 50.35 | 0.32 | 0.05 | 0.0 | 0.22 |  | 18ad176ed9-dirty | Laptop Quadro T1000 |
| Full (M1+Track+Luật+M2) | heuristic | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 16.45 | 10.15 | 50.04 | 0.3 | 0.05 | 0.0 | 0.24 |  | 18ad176ed9-dirty | Laptop Quadro T1000 |
| 2 luồng | heuristic | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 9.01 | 13.41 | 96.75 | 0.48 | 0.07 | 0.0 | 0.34 | 18.01 | 18ad176ed9-dirty | Laptop Quadro T1000 luồng 1/2 |
| 2 luồng | heuristic | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 9.0 | 13.37 | 96.86 | 0.45 | 0.07 | 0.0 | 0.37 | 18.01 | 18ad176ed9-dirty | Laptop Quadro T1000 luồng 2/2 |
| Full (M1+Track+Luật+M2) | tcn | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 9.06 | 8.29 | 48.86 | 0.22 | 0.04 | 50.92 | 2.04 |  | 18ad176ed9-dirty | Laptop Quadro T1000 (TCN thật, pose m, every=1) |
| Full (M1+Track+Luật+M2) | tcn | Quadro T1000 with Max-Q Design | 640 | yt_ToF4c00sccE.mp4 | 900 | 11.64 | 8.27 | 49.39 | 0.25 | 0.04 | 25.76 | 2.19 |  | 18ad176ed9-dirty | Laptop Quadro T1000 (TCN thật, pose m, every=2) |
| (mọi cấu hình) | | Kaggle T4 | | | | chưa đo | | | | | | | | | chưa đo |

Các cột `decode..m2` tính bằng ms/frame (decode gồm resize về imgsz x imgsz). Dòng mock (gpu `n/a (mock)`) chỉ chứng minh script chạy, KHÔNG phải số đo. `m2` = heuristic/mock chỉ tốn vài phần ms; `tcn` có thêm cột pose (YOLOv8m-pose). Hậu tố `-dirty` ở commit = working tree có thay đổi chưa commit lúc đo.
