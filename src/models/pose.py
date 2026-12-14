"""Bọc YOLOv8-pose -> DTO thuần (không để Results/tensor lọt ra ngoài). ultralytics chỉ import khi khởi tạo."""


class UltralyticsPose:
    def __init__(self, weights="yolov8m-pose.pt", imgsz=640, device="", conf=0.25):
        from ultralytics import YOLO  # lazy
        self.model = YOLO(weights)
        self.imgsz, self.device, self.conf = imgsz, device, conf

    def __call__(self, frame):
        """-> [{"bbox":[x1,y1,x2,y2] (0-1), "conf": float, "kp": [[x,y,conf]*17] (0-1)}]"""
        res = self.model(frame, imgsz=self.imgsz, device=self.device or None, conf=self.conf, verbose=False)[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxyn.cpu().numpy()
        scores = res.boxes.conf.cpu().tolist()
        xy = res.keypoints.xyn.cpu().numpy()
        kc = res.keypoints.conf
        kc = kc.cpu().numpy() if kc is not None else None
        poses = []
        for i in range(len(boxes)):
            c = kc[i] if kc is not None else [1.0] * xy.shape[1]
            kp = [[float(xy[i, j, 0]), float(xy[i, j, 1]), float(c[j])] for j in range(xy.shape[1])]
            poses.append({"bbox": [float(v) for v in boxes[i]], "conf": scores[i], "kp": kp})
        return poses
