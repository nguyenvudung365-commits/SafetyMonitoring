"""TrackTrack với M3 ReID riêng, nhận bbox người từ M1."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DEFAULT_M3_WEIGHTS = "yolo26n-reid.onnx"


class TrackTrackReID:
    prefer_full_boxes = True

    def __init__(self, weights=DEFAULT_M3_WEIGHTS):
        if Path(weights).suffix.lower() != ".onnx":
            raise ValueError("--m3-weights cần là model ReID .onnx")
        if weights != DEFAULT_M3_WEIGHTS and not Path(weights).is_file():
            raise FileNotFoundError(f"Không tìm thấy model M3: {weights}")

        from ultralytics.trackers.track_tracker import TRACKTRACK
        from ultralytics.utils import ROOT, YAML

        args = YAML.load(ROOT / "cfg/trackers/tracktrack.yaml")
        # Khung yếu vẫn có thể nối ID, nhưng không dễ giành ID khi hai người đi ngang nhau.
        args.update(with_reid=True, model=weights, device="cpu", gmc_method="none",
                    track_high_thresh=0.35, track_low_thresh=0.20, new_track_thresh=0.45, track_buffer=45,
                    iou_weight=0.48, reid_weight=0.52, penalty_p=0.27)
        self._tracker = TRACKTRACK(SimpleNamespace(**args))
        self.max_lost = self._tracker.max_time_lost

    @property
    def alive_ids(self):
        # M2 cần giữ bộ đệm pose cho cả ID mất dấu tạm thời.
        return {track.track_id for track in (*self._tracker.tracked_stracks, *self._tracker.lost_stracks)}

    def update_people(self, people, frame):
        if frame is None:
            raise ValueError("M3 cần frame gốc để trích đặc trưng ngoại hình")
        from ultralytics.engine.results import Boxes

        height, width = frame.shape[:2]
        rows = []
        original_boxes = []
        for person in people:
            x1, y1, x2, y2 = person["bbox"]
            conf = person["conf"]
            if x2 <= x1 or y2 <= y1 or not np.isfinite([x1, y1, x2, y2, conf]).all():
                continue
            rows.append([x1 * width, y1 * height, x2 * width, y2 * height, conf, person["cls"]])
            original_boxes.append(person["bbox"])
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), (height, width))
        tracks = self._tracker.update(boxes, img=frame)
        # Dùng chỉ số detection để trả bbox M1 gốc; tầng luật tra confidence theo đúng bbox đó.
        return [{"track_id": int(row[4]), "bbox": original_boxes[int(row[-1])]} for row in tracks]
