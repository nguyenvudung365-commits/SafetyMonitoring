"""3 nhánh hậu xử lý output M1: PPE, vùng cấm, khoảng cách người–máy."""
from rules.safety_rules import (
    CLASS_PERSON, CLASS_MACHINERY,
    assign_ppe, ppe_flags, zone_violation, machinery_violation, load_config, overlap_ratio,
)
from tracking.bytetrack import ByteTracker, iou


PPE_TYPES = ("no_helmet", "no_vest")


def _is_partial_person(part, full):
    """Bỏ khung thân trên khi M1 cũng thấy người đó với khung cao hơn."""
    a, b = part["bbox"], full["bbox"]
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    # Hai người sát nhau vẫn được giữ nếu không gần như cùng bề ngang và mép trên.
    return (0.35 * bh <= ah <= 0.85 * bh
            and 0.8 * bw <= aw <= 1.15 * bw
            and abs(a[1] - b[1]) <= 0.10 * bh
            and overlap_ratio(a, b) >= 0.90
            and part["conf"] - full["conf"] <= 0.20)


def split_detections(dets):
    """dets: list {cls, conf, bbox}."""
    persons, machines, others = [], [], []
    for d in dets:
        if d["cls"] == CLASS_PERSON:
            persons.append(d)
        elif d["cls"] == CLASS_MACHINERY:
            machines.append(d)
        else:
            others.append(d)
    return persons, machines, others


def add_pose_people(detections, poses, conf):
    """Bổ sung bbox người từ pose; giữ nguyên các lớp PPE và máy của M1."""
    combined = list(detections)
    people = [d["bbox"] for d in detections if d["cls"] == CLASS_PERSON]
    for pose in sorted((p for p in poses if p["conf"] >= conf), key=lambda p: -p["conf"]):
        box = pose["bbox"]
        if any(iou(box, other) >= 0.30
               or max(overlap_ratio(box, other), overlap_ratio(other, box)) >= 0.75
               for other in people):
            continue
        combined.append({"cls": CLASS_PERSON, "conf": pose["conf"], "bbox": box, "source": "pose"})
        people.append(box)
    return combined


def evaluate_person(person_bbox, others, machines, polygons, cfg, person_conf=1.0):
    # Gom các tín hiệu hình học/PPE của một người trong một frame; chưa tạo event ngay.
    th = cfg["thresholds"]
    flags = ppe_flags(person_bbox, others, conf_th=th["ppe_conf"])
    # vùng cấm cần person conf cao hơn ngưỡng detect mặc định để loại móc cẩu/vật nhỏ bị nhận nhầm
    in_zone = person_conf >= th.get("zone_person_conf", 0.0) and zone_violation(person_bbox, polygons)
    machinery_conf = th.get("machinery_conf", 0.0)
    near_m = machinery_violation(
        person_bbox, [m["bbox"] for m in machines if m.get("conf", 0.0) >= machinery_conf],
        k=th.get("machinery_k", 0.5), cabin_overlap=th.get("cabin_overlap", 0.8),
    )
    vtypes = []
    if flags["no_helmet"]:
        vtypes.append("no_helmet")
    if flags["no_vest"]:
        vtypes.append("no_vest")
    if in_zone:
        vtypes.append("zone")
    if near_m:
        vtypes.append("machinery")
    return vtypes


class RuleEngine:
    def __init__(self, cfg, fps=30, tracker=None):
        self.cfg = cfg
        self.tracker = ByteTracker() if tracker is None else tracker
        self.state = None
        from rules.safety_rules import SafetyState
        t = cfg["temporal"]
        self.state = SafetyState(cooldown_sec=t["cooldown_sec"], fps=fps)
        self.history = {}  # (track_id, vtype) -> list[bool]
        self.ppe_last_evidence = {}  # (track_id, vtype) -> frame của dấu hiệu vi phạm đã xác nhận
        self.ppe_display_gap = max(1, round(fps))  # giữ trạng thái qua tối đa một giây mất dấu PPE
        self.n_ppe = t["ppe_frames"]
        self.n_fall = t["fall_frames"]
        self.fall_conf = cfg["thresholds"]["fall_conf"]
        self.dedup_frames = int(t.get("dedup_sec", 3) * fps)
        self.dedup_iou = cfg["thresholds"].get("dedup_iou", 0.2)
        self.alerted = {}  # track_id -> {types, bbox, last_seen}: để gộp sự kiện khi tracker đổi id
        self.last_seen = {}  # track_id -> frame_idx thấy gần nhất, để dọn state của track đã chết
        # id không tái sử dụng; quá hạn này (đủ cho dedup + tracker giữ track mất) thì state vô dụng
        self.prune_after = self.dedup_frames + self.tracker.max_lost + 1
        self.polygons = [z["polygon"] for z in cfg.get("zones", {}).get("forbidden", [])]

    def track(self, detections, frame=None):
        """Chỉ chạy tracker trên các detection 'person' -> [{track_id, bbox}].
        Nếu gọi hàm này thì phải truyền kết quả vào step(tracks=...), không để tracker chạy 2 lần/frame."""
        persons = sorted((d for d in detections if d["cls"] == CLASS_PERSON),
                         key=lambda d: d["conf"], reverse=True)
        if getattr(self.tracker, "prefer_full_boxes", False):
            persons = [p for p in persons if not any(_is_partial_person(p, other) for other in persons)]
        kept = []
        for person in persons:
            box = person["bbox"]
            # Cùng người có thể có bbox lồng nhau; không loại hai box chỉ vì đứng sát nhau.
            if any(iou(box, other) >= 0.60 and max(overlap_ratio(box, other), overlap_ratio(other, box)) >= 0.90
                   for other in (p["bbox"] for p in kept)):
                continue
            kept.append(person)
        return self.tracker.update_people(kept, frame)

    def step(self, detections, frame_idx, fall_probs=None, tracks=None):
        """fall_probs: {track_id: P(falling|fallen)} từ M2; None = không chạy M2 (bỏ qua nhánh fall).
        tracks: kết quả của self.track(detections) cùng frame; None = tự gọi tracker (hành vi cũ)."""
        # Mỗi frame: đánh giá thô -> xác nhận liên tiếp -> cooldown -> chống trùng -> gộp event.
        persons, machines, others = split_detections(detections)
        if tracks is None:
            tracks = self.track(detections)
        # conf_by_box tra theo tuple(bbox): đúng vì tracker trả bbox của detection (không phải bbox Kalman).
        conf_by_box = {tuple(p["bbox"]): p["conf"] for p in persons}
        ppe_by_track = assign_ppe(tracks, others, self.cfg["thresholds"]["ppe_conf"])
        active_ppe = {}
        alerts = []
        seen = set()
        seen_now = {t["track_id"] for t in tracks}
        for tr in tracks:
            vtypes = evaluate_person(tr["bbox"], ppe_by_track.get(tr["track_id"], ()), machines, self.polygons, self.cfg,
                                   person_conf=conf_by_box.get(tuple(tr["bbox"]), 1.0))
            if fall_probs is not None and fall_probs.get(tr["track_id"], 0.0) > self.fall_conf:
                vtypes.append("fall")
            tid = tr["track_id"]
            if self.last_seen.get(tid) != frame_idx - 1:
                self.history.pop((tid, "fall"), None)
            seen.add(tid)
            self.last_seen[tid] = frame_idx
            for vt in (*PPE_TYPES, "zone", "machinery", "fall"):
                if vt == "fall" and fall_probs is None:
                    continue
                n_conf = self.n_fall if vt == "fall" else self.n_ppe
                key = (tr["track_id"], vt)
                hist = self.history.setdefault(key, [])
                observed = vt in vtypes
                hist.append(observed)
                if len(hist) > n_conf:
                    del hist[:-n_conf]
                confirmed = self.state.confirm(hist, n_conf)
                if vt in PPE_TYPES:
                    last = self.ppe_last_evidence.get(key)
                    recent = last is not None and frame_idx - last <= self.ppe_display_gap
                    if confirmed or (observed and recent):
                        self.ppe_last_evidence[key] = frame_idx
                    elif not recent:
                        self.ppe_last_evidence.pop(key, None)
                    if key in self.ppe_last_evidence:
                        active_ppe.setdefault(tr["track_id"], []).append(vt)
                if confirmed and self.state.should_alert(
                    tr["track_id"], vt, frame_idx
                ):
                    if self._is_duplicate(tr, vt, frame_idx, seen_now):
                        self.alerted.setdefault(tr["track_id"], {"types": set()})["types"].add(vt)
                        continue
                    alerts.append({
                        "track_id": tr["track_id"], "type": vt, "frame": frame_idx,
                        "bbox": tr["bbox"],
                    })
        for al in alerts:
            rec = self.alerted.setdefault(al["track_id"], {"types": set()})
            rec["types"].update(al["type"].split("+"))
        for tr in tracks:
            rec = self.alerted.get(tr["track_id"])
            if rec is not None:
                rec["bbox"], rec["last_seen"] = tr["bbox"], frame_idx
        self._prune(frame_idx)
        return {
            "tracks": tracks, "alerts": merge_alerts(alerts), "ppe_by_track": ppe_by_track,
            "active_ppe": {tid: "+".join(types) for tid, types in active_ppe.items()},
        }

    def _prune(self, frame_idx):
        """Xoá history/alerted/cooldown của track không còn xuất hiện, tránh rò bộ nhớ trên luồng dài."""
        dead = {tid for tid, last in self.last_seen.items() if frame_idx - last > self.prune_after}
        if not dead:
            return
        for tid in dead:
            del self.last_seen[tid]
            self.alerted.pop(tid, None)
        for key in [k for k in self.history if k[0] in dead]:
            del self.history[key]
            self.ppe_last_evidence.pop(key, None)
        for key in [k for k in self.state.last_alert if k[0] in dead]:
            del self.state.last_alert[key]

    def _is_duplicate(self, tr, vt, frame_idx, seen_now):
        """Cùng loại vi phạm đã báo cho một track vừa mất id ở gần vị trí này -> cùng một người."""
        # Tracker có thể đổi ID; bbox gần track vừa mất được coi là cùng người.
        for tid, rec in self.alerted.items():
            if tid == tr["track_id"] or tid in seen_now or vt not in rec["types"]:
                continue
            if frame_idx - rec["last_seen"] <= self.dedup_frames and iou(tr["bbox"], rec["bbox"]) >= self.dedup_iou:
                return True
        return False


def merge_alerts(alerts):
    """Gộp các vi phạm cùng track_id xác nhận trong cùng frame thành 1 event (type nối bằng '+')."""
    by_id = {}
    for al in alerts:
        if al["track_id"] in by_id:
            by_id[al["track_id"]]["types"].append(al["type"])
        else:
            by_id[al["track_id"]] = {**al, "types": [al["type"]]}
    for al in by_id.values():
        al["type"] = "+".join(al["types"])
    return list(by_id.values())
