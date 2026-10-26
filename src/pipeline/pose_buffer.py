"""Buffer keypoint theo track_id + ghép pose với track. Chỉ dùng numpy (không torch/ultralytics)."""
from collections import deque

import numpy as np

from tracking.bytetrack import iou


def match_poses_to_tracks(poses, tracks, iou_th=0.3):
    """poses: [{"bbox":[x1,y1,x2,y2], "kp": 17x3}]; tracks: [{"track_id", "bbox"}] -> {track_id: pose}.
    Greedy theo IoU giảm dần; 1 pose <-> 1 track; IoU < iou_th thì không ghép."""
    pairs = []
    for ti, tr in enumerate(tracks):
        for pi, po in enumerate(poses):
            v = iou(tr["bbox"], po["bbox"])
            if v >= iou_th:
                pairs.append((v, ti, pi))
    pairs.sort(key=lambda x: -x[0])
    used_t, used_p, out = set(), set(), {}
    for _, ti, pi in pairs:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        out[tracks[ti]["track_id"]] = poses[pi]
    return out


def _interp_missing(arr, valid):
    """Nội suy tuyến tính theo trục thời gian (axis 0) cho các frame không hợp lệ; mép thì giữ giá trị gần nhất."""
    out = arr.copy()
    idx = np.flatnonzero(valid)
    t = np.arange(len(valid))
    flat = out.reshape(len(valid), -1)
    for j in range(flat.shape[1]):
        flat[~valid, j] = np.interp(t[~valid], idx, flat[idx, j])
    return out


class PoseBuffer:
    def __init__(self, window=30, kp_conf=0.3, min_valid_ratio=0.7):
        self.window, self.kp_conf, self.min_valid_ratio = window, kp_conf, min_valid_ratio
        self.buf = {}  # track_id -> deque[(kp (17,3) | None, bbox (4,))]

    def push(self, track_id, kp, bbox):
        """kp None = frame thiếu pose. Chỉ giữ bản sao numpy (không giữ tensor/Results)."""
        d = self.buf.setdefault(track_id, deque(maxlen=self.window))
        d.append((None if kp is None else np.array(kp, np.float32).reshape(17, 3), np.array(bbox, np.float32)))

    def ready(self):
        """{track_id: (kp (window,17,3), bbox (window,4))} cho track đủ window frame và đủ tỉ lệ frame hợp lệ."""
        out = {}
        for tid, d in self.buf.items():
            if len(d) < self.window:
                continue
            valid = np.array([e[0] is not None for e in d])
            if valid.mean() < self.min_valid_ratio or valid.sum() < 1:
                continue
            kp = np.stack([e[0] if e[0] is not None else np.zeros((17, 3), np.float32) for e in d])
            bb = np.stack([e[1] for e in d])
            if not valid.all():
                kp, bb = _interp_missing(kp, valid), _interp_missing(bb, valid)
            out[tid] = (kp.astype(np.float32), bb.astype(np.float32))
        return out

    def drop(self, alive_ids):
        for tid in [t for t in self.buf if t not in alive_ids]:
            del self.buf[tid]
