"""Đặc trưng 37 chiều/frame cho M2 (TCN té ngã).

Bám sát `m2_features.build_features` trong gói bàn giao của Năng (năng/fall_detection_m2_outputs/):
  [0:34]  toạ độ (x, y) của 17 keypoint COCO, chuẩn hoá theo bbox người: x_hat=(x-xmin)/w, y_hat=(y-ymin)/h (Eq.4)
  [34]    w/h của bbox
  [35]    góc trục thân theta = atan2(|y_vai - y_hông|, |x_vai - x_hông| + 1e-5)
  [36]    vận tốc dọc trọng tâm v_y = (yc_t - yc_{t-1}) / h_t
Sau đó nan_to_num + clip [-10, 10]. Z-score (mu, sd trong scaler.npz) do TCNFallClassifier áp dụng.

Khác biệt duy nhất với bản của Năng: đầu vào ở đây đã CHUẨN HOÁ THEO ẢNH (0-1) và bbox là xyxy; `aspect` = W/H của
khung hình gốc để khôi phục tỉ lệ pixel (w/h và theta nhạy với tỉ lệ khung hình). Phần nội suy keypoint thiếu theo
thời gian làm ở PoseBuffer; phần keypoint conf thấp (< kp_conf) nội suy theo thời gian làm ở đây, như bản của Năng.

TRẠNG THÁI: đã đối chiếu công thức với m2_features.py của Năng; chưa có file .npz mẫu + output kỳ vọng từ Năng nên
chưa so khớp số học đầu-cuối (test hiện chỉ kiểm shape/NaN/bất biến). Cần Năng xác nhận trước khi tin con số TCN.
"""
import numpy as np

N_FEATURES = 37


def features_37(kp_seq, bbox_seq, aspect=1.0, kp_conf=0.30):
    """kp_seq (T,17,3): x,y chuẩn hoá ảnh + conf; bbox_seq (T,4) xyxy chuẩn hoá ảnh -> (T,37) float32, không NaN."""
    kp = np.asarray(kp_seq, np.float64).copy()
    bb = np.asarray(bbox_seq, np.float64)
    T = len(kp)
    if T == 0:
        return np.zeros((0, N_FEATURES), np.float32)
    a = float(aspect) if aspect and aspect > 0 else 1.0
    kp[:, :, 0] *= a  # về tỉ lệ pixel (đồng dạng với toạ độ pixel của Năng)
    x1, y1, x2, y2 = bb[:, 0] * a, bb[:, 1], bb[:, 2] * a, bb[:, 3]
    xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = np.maximum(x2 - x1, 1e-3), np.maximum(y2 - y1, 1e-3)

    # keypoint conf thấp -> nội suy theo thời gian (giống build_features, bước 2)
    t_all = np.arange(T)
    for k in range(17):
        good = kp[:, k, 2] >= kp_conf
        bad = ~good
        if not bad.any():
            continue
        if good.sum() >= 2:
            for c in (0, 1):
                kp[bad, k, c] = np.interp(t_all[bad], t_all[good], kp[good, k, c])
        elif good.sum() == 1:
            for c in (0, 1):
                kp[bad, k, c] = kp[good, k, c][0]
        else:
            kp[bad, k, 0], kp[bad, k, 1] = xc[bad], yc[bad]

    nx = (kp[:, :, 0] - (xc - w / 2)[:, None]) / w[:, None]
    ny = (kp[:, :, 1] - (yc - h / 2)[:, None]) / h[:, None]
    norm = np.stack([nx, ny], axis=2).reshape(T, 34)
    wh = w / h
    sx, sy = (kp[:, 5, 0] + kp[:, 6, 0]) / 2, (kp[:, 5, 1] + kp[:, 6, 1]) / 2
    hx, hy = (kp[:, 11, 0] + kp[:, 12, 0]) / 2, (kp[:, 11, 1] + kp[:, 12, 1]) / 2
    theta = np.arctan2(np.abs(sy - hy), np.abs(sx - hx) + 1e-5)
    vy = np.zeros(T)
    vy[1:] = (yc[1:] - yc[:-1]) / h[1:]
    out = np.concatenate([norm, wh[:, None], theta[:, None], vy[:, None]], axis=1)
    return np.clip(np.nan_to_num(out), -10, 10).astype(np.float32)
