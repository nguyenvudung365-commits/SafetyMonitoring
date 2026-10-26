"""Nhánh M2 trong pipeline: pose (mỗi K frame) -> ghép với track -> PoseBuffer -> bộ phân loại -> fall_probs.
Dùng chung cho stream.py và tools/bench_fps.py. Chỉ numpy; pose model được tiêm vào (pose_fn) nên không import torch."""
import time

import numpy as np

from pipeline.pose_buffer import PoseBuffer, match_poses_to_tracks


class M2Runner:
    def __init__(self, classifier, m2_cfg=None, pose_fn=None, aspect=1.0):
        c = m2_cfg or {}
        self.clf = classifier
        self.clf.aspect = aspect
        self.pose_fn = pose_fn
        self.every = max(1, int(c.get("every", 1)))
        self.iou_th = c.get("pose_match_iou", 0.3)
        self.buffer = PoseBuffer(int(c.get("window_size", classifier.window)), c.get("kp_conf", 0.3),
                                 c.get("min_valid_ratio", 0.7))
        self.last = {}  # track_id -> (kp, bbox) pose gần nhất, dùng lại ở frame không chạy pose (--m2-every K)
        self.pose_s = self.m2_s = 0.0
        if classifier.needs_pose and pose_fn is None:
            raise ValueError("Bộ phân loại này cần pose model (pose_fn) nhưng không được cung cấp.")

    def step(self, frame, tracks, frame_idx, alive_ids):
        """tracks: kết quả engine.track(); alive_ids: id còn sống trong tracker. Trả fall_probs {track_id: p}.

        Khác biệt so với pipeline gốc của Năng (cần biết khi so số liệu):
        - Frame thiếu: track không ghép được pose, hoặc còn sống nhưng vắng trong `tracks`, được push (None, bbox).
          PoseBuffer.ready() nội suy tuyến tính MỌI khoảng trống miễn là tỉ lệ frame hợp lệ >= min_valid_ratio;
          Năng chỉ nội suy khoảng trống liên tiếp <= max_gap=8, dài hơn thì bỏ cửa sổ.
        - Luật quyết định: ở đây p_fall = 1 - p_normal rồi so ngưỡng > 0.7 (cộng dồn mọi lớp không-normal);
          Năng dùng argmax > 0 (lớp dự đoán khác normal) và max prob > 0.7 (chỉ lớp thắng).
          Hai luật có thể cho kết quả khác nhau khi xác suất chia đều giữa nhiều lớp té."""
        if self.clf.needs_pose:
            if frame_idx % self.every == 0:
                t = time.time()
                matched = match_poses_to_tracks(self.pose_fn(frame), tracks, self.iou_th)
                self.pose_s += time.time() - t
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
        probs = self.clf.predict_batch(self.buffer.ready())
        self.m2_s += time.time() - t
        return probs
