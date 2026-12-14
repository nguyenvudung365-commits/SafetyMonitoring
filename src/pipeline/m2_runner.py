"""Nhánh M2 trong pipeline: pose (mỗi K frame) -> ghép với track -> PoseBuffer -> bộ phân loại -> fall_probs.
Dùng chung cho stream.py và tools/bench_fps.py. Chỉ numpy; pose model được tiêm vào (pose_fn) nên không import torch."""
import time

import numpy as np

from pipeline.pose_buffer import PoseBuffer, match_poses_to_tracks


def has_fall_motion(kp, bbox, aspect, kp_conf, min_drop):
    """Tìm pha hạ người gần đây, đồng thời bbox thấp đi hoặc vai–hông chuyển sang ngang."""
    shoulders, hips = kp[:, 5:7], kp[:, 11:13]
    shoulder_xy = shoulders[:, :, :2].mean(axis=1)
    hip_xy = hips[:, :, :2].mean(axis=1)
    torso = hip_xy - shoulder_xy
    vertical = np.abs(torso[:, 1]) / np.maximum(1e-4, np.hypot(torso[:, 0] * aspect, torso[:, 1]))
    valid_torso = (kp[:, [5, 6, 11, 12], 2] >= kp_conf).all(axis=1)
    box_center = (bbox[:, 1] + bbox[:, 3]) / 2
    box_height = bbox[:, 3] - bbox[:, 1]
    torso_center = (hip_xy[:, 1] + shoulder_xy[:, 1]) / 2
    if len(bbox) < 7:
        return False

    # Trung vị ba frame giảm rung bbox/pose; không dùng frame sau thời điểm hiện tại.
    features = np.column_stack((box_center, box_height, torso_center, vertical))
    smoothed = np.median(np.lib.stride_tricks.sliding_window_view(features, 3, axis=0), axis=2)
    past, now = np.triu_indices(len(smoothed), k=4)
    nearby = (now >= len(smoothed) - 18) & (now - past <= 15)
    past, now = past[nearby], now[nearby]
    a, b = smoothed[past], smoothed[now]
    required_drop = min_drop * np.maximum(1e-3, a[:, 1])
    box_drop = (b[:, 0] - a[:, 0] >= required_drop) & (b[:, 1] <= 0.78 * a[:, 1])
    if np.any(box_drop):
        return True

    reliable = np.lib.stride_tricks.sliding_window_view(valid_torso, 3).sum(axis=1) >= 2
    torso_drop = (b[:, 2] - a[:, 2] >= required_drop) & (a[:, 3] - b[:, 3] >= 0.15) & (b[:, 3] <= 0.75)
    return bool(np.any(reliable[past] & reliable[now] & torso_drop))


class M2Runner:
    def __init__(self, classifier, m2_cfg=None, pose_fn=None, aspect=1.0, *, fall_conf=0.70):
        c = m2_cfg or {}
        self.clf = classifier
        self.clf.aspect = aspect
        self.pose_fn = pose_fn
        self.every = max(1, int(c.get("every", 1)))
        self.pose_person_conf = float(c.get("pose_person_conf", 0)) if pose_fn is not None and self.every == 1 else 0.0
        if not 0 <= self.pose_person_conf <= 1:
            raise ValueError("m2.pose_person_conf phải trong [0, 1] (0 = tắt)")
        self.fall_motion_drop = float(c.get("fall_motion_drop", 0)) if classifier.needs_pose else 0.0
        if not 0 <= self.fall_motion_drop <= 1:
            raise ValueError("m2.fall_motion_drop phải trong [0, 1] (0 = tắt)")
        self.fall_conf = fall_conf
        self.raw_fall_probs = {}
        self.iou_th = c.get("pose_match_iou", 0.3)
        self.buffer = PoseBuffer(int(c.get("window_size", classifier.window)), c.get("kp_conf", 0.3),
                                 c.get("min_valid_ratio", 0.7))
        self.last = {}  # track_id -> (kp, bbox) pose gần nhất, dùng lại ở frame không chạy pose (--m2-every K)
        self.pose_s = self.m2_s = 0.0
        if classifier.needs_pose and pose_fn is None:
            raise ValueError("Bộ phân loại này cần pose model (pose_fn) nhưng không được cung cấp.")

    def detect_poses(self, frame):
        start = time.perf_counter()
        poses = self.pose_fn(frame)
        self.pose_s += time.perf_counter() - start
        return poses

    def step(self, frame, tracks, frame_idx, alive_ids, *, poses=None):
        """tracks: kết quả engine.track(); alive_ids: id còn sống trong tracker. Trả fall_probs {track_id: p}.

        Khác biệt so với pipeline gốc của Năng (cần biết khi so số liệu):
        - Frame thiếu: track không ghép được pose, hoặc còn sống nhưng vắng trong `tracks`, được push (None, bbox).
          PoseBuffer.ready() nội suy tuyến tính MỌI khoảng trống miễn là tỉ lệ frame hợp lệ >= min_valid_ratio;
          Năng chỉ nội suy khoảng trống liên tiếp <= max_gap=8, dài hơn thì bỏ cửa sổ.
        - Luật quyết định: ở đây p_fall = 1 - p_normal rồi so ngưỡng > 0.7 (cộng dồn mọi lớp không-normal);
          Năng dùng argmax > 0 (lớp dự đoán khác normal) và max prob > 0.7 (chỉ lớp thắng).
          Hai luật có thể cho kết quả khác nhau khi xác suất chia đều giữa nhiều lớp té.
        - Nếu bật fall_motion_drop, chỉ chuyển điểm cao sang luật cảnh báo khi cửa sổ có chuyển động hạ người."""
        if self.clf.needs_pose:
            if frame_idx % self.every == 0:
                if poses is None:
                    poses = self.detect_poses(frame)
                matched = match_poses_to_tracks(poses, tracks, self.iou_th)
                for tid, po in matched.items():
                    self.last[tid] = (po["kp"], po["bbox"])
                # track không ghép được pose ở frame chạy pose -> thiếu thật (None), không dùng lại pose cũ
                for tr in tracks:
                    tid = tr["track_id"]
                    if tid in matched:
                        self.buffer.push(tid, *self.last[tid])
                    else:
                        self.last.pop(tid, None)
                        self.buffer.push(tid, None, tr["bbox"])
            else:
                # frame lẻ khi every>1: LẶP LẠI pose gần nhất để không làm hỏng tỉ lệ frame hợp lệ
                for tr in tracks:
                    tid = tr["track_id"]
                    if tid in self.last:
                        self.buffer.push(tid, *self.last[tid])
                    else:
                        self.buffer.push(tid, None, tr["bbox"])
            # id còn sống trong tracker nhưng không có trong tracks frame này (track đang "mất dấu" tạm):
            # đẩy frame không hợp lệ (None, bbox gần nhất) để buffer vẫn tiến theo thời gian, giống cách
            # pipeline của Năng đánh dấu frame thiếu. Chưa từng có bbox thì bỏ qua.
            present = {tr["track_id"] for tr in tracks}
            for tid in alive_ids:
                if tid in present or tid not in self.buffer.buf or not self.buffer.buf[tid]:
                    continue
                self.last.pop(tid, None)
                self.buffer.push(tid, None, self.buffer.buf[tid][-1][1])
        else:
            # Mock/Heuristic chỉ cần bbox: không chạy pose, keypoint giả (conf 0) nhưng đánh dấu hợp lệ
            zero = np.zeros((17, 3), np.float32)
            for tr in tracks:
                self.buffer.push(tr["track_id"], zero, tr["bbox"])
        self.buffer.drop(set(alive_ids))
        for tid in [t for t in self.last if t not in alive_ids]:
            del self.last[tid]
        t = time.time()
        ready = self.buffer.ready()
        probs = self.raw_fall_probs = self.clf.predict_batch(ready)
        if self.fall_motion_drop:
            probs = probs.copy()
            for tid, prob in self.raw_fall_probs.items():
                if prob > self.fall_conf and not has_fall_motion(
                    *ready[tid], self.clf.aspect, self.buffer.kp_conf, self.fall_motion_drop
                ):
                    probs[tid] = 0.0
        self.m2_s += time.time() - t
        return probs
