"""IoU tracker có Kalman filter (hằng vận tốc) — chỉ phụ thuộc numpy.

Mỗi track giữ một Kalman filter trên (cx, cy, w, h) + vận tốc. Mỗi frame dự đoán vị trí
trước rồi mới ghép IoU với detection, nên người đi nhanh hoặc bị che vài frame vẫn giữ id.
bbox trả ra là bbox của detection (không phải trạng thái đã lọc) để khớp conf theo bbox.
"""
import numpy as np


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _to_z(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def _to_box(z):
    cx, cy, w, h = z[:4]
    w, h = max(w, 1e-6), max(h, 1e-6)
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


class KalmanBox:
    """Kalman hằng vận tốc, trạng thái [cx, cy, w, h, vcx, vcy, vw, vh]; nhiễu tỉ lệ theo chiều cao box."""

    STD_POS = 1.0 / 20
    STD_VEL = 1.0 / 160

    def __init__(self, box):
        z = _to_z(box)
        self.x = np.concatenate([z, np.zeros(4)])
        h = z[3]
        std = np.array([2 * self.STD_POS * h] * 4 + [10 * self.STD_VEL * h] * 4)
        self.P = np.diag(std ** 2)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def predict(self):
        h = max(self.x[3], 1e-3)
        std = np.array([self.STD_POS * h] * 4 + [self.STD_VEL * h] * 4)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(std ** 2)
        self.x[2:4] = np.maximum(self.x[2:4], 1e-6)

    def update(self, box):
        z = _to_z(box)
        std = np.array([self.STD_POS * max(self.x[3], 1e-3)] * 4)
        S = self.H @ self.P @ self.H.T + np.diag(std ** 2)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        return _to_box(self.x)


class ByteTracker:
    def __init__(self, iou_thresh=0.3, max_lost=30):
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.next_id = 1
        self.tracks = {}  # id -> {kf, bbox, lost}

    def update(self, detections):
        """detections: list of [x1,y1,x2,y2] (chuẩn hoá 0-1).
        Returns list of dict {track_id, bbox}.
        """
        for t in self.tracks.values():
            t["kf"].predict()
            t["pred"] = t["kf"].box()

        used_det = set()
        used_tid = set()
        pairs = []
        for tid, t in self.tracks.items():
            for i, det in enumerate(detections):
                pairs.append((iou(t["pred"], det), tid, i))
        pairs.sort(reverse=True)

        assigned = []
        for score, tid, i in pairs:
            if score < self.iou_thresh:
                break
            if tid in used_tid or i in used_det:
                continue
            used_tid.add(tid)
            used_det.add(i)
            t = self.tracks[tid]
            t["kf"].update(detections[i])
            t["bbox"], t["lost"] = detections[i], 0
            assigned.append({"track_id": tid, "bbox": detections[i]})

        for tid, t in list(self.tracks.items()):
            if tid not in used_tid:
                t["lost"] += 1
                if t["lost"] > self.max_lost:
                    del self.tracks[tid]

        for i, det in enumerate(detections):
            if i in used_det:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"kf": KalmanBox(det), "bbox": det, "lost": 0}
            assigned.append({"track_id": tid, "bbox": det})

        return assigned
