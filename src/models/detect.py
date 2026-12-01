"""M1 suy luận trên ảnh giữ tỉ lệ; trả bbox chuẩn hoá theo khung gốc."""


def detect_m1(detector, frame, imgsz, device):
    result = detector(frame, imgsz=imgsz, device=device, verbose=False)[0]
    if result.boxes is None:
        return []
    height, width = frame.shape[:2]
    return [
        {"cls": int(row[-1]), "conf": row[-2],
         "bbox": [row[0] / width, row[1] / height, row[2] / width, row[3] / height]}
        for row in result.boxes.data.cpu().tolist()
    ]
