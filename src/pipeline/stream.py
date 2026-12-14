"""Khung pipeline đọc video — mock + RuleEngine + event log + Telegram + ảnh minh chứng."""
import argparse, json, os, sys, time, cv2, yaml, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.postprocess import PPE_TYPES, RuleEngine, add_pose_people
from models.detect import detect_m1
from storage.events import EventDB
from alerts.telegram import TelegramAlerter
from pipeline.run_meta import write_run_meta
from tracking.reid import DEFAULT_M3_WEIGHTS, TrackTrackReID


_NAMES = {0: "person", 1: "helmet", 2: "no_helmet", 3: "vest", 4: "no_vest", 5: "machinery"}
_COLORS = {
    0: (80, 200, 80), 1: (255, 200, 0), 2: (0, 0, 255),
    3: (0, 255, 128), 4: (0, 140, 255), 5: (0, 255, 255),
}


def _xyxy(bbox, w, h):
    x1, y1, x2, y2 = bbox
    return int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)


_VIOLATION_CLS = {"no_helmet": 2, "no_vest": 4, "machinery": 5}


def violation_conf(dets, vtype, person_bbox, fallback, *, owned_ppe=None):
    """Conf cao nhất của detection đúng lớp vi phạm; PPE chỉ xét detection đã ghép với người nếu có.
    vtype gộp dạng 'no_vest+machinery' -> lấy max qua từng loại."""
    if "+" in vtype:
        return max(violation_conf(dets, t, person_bbox, fallback, owned_ppe=owned_ppe) for t in vtype.split("+"))
    cls = _VIOLATION_CLS.get(vtype)
    best = None
    for d in owned_ppe if owned_ppe is not None and cls in (2, 4) else dets:
        if d["cls"] != cls:
            continue
        x1, y1, x2, y2 = d["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        px1, py1, px2, py2 = person_bbox
        if cls == 5 or (px1 <= cx <= px2 and py1 <= cy <= py2):
            best = d["conf"] if best is None else max(best, d["conf"])
    return best if best is not None else fallback


def save_evidence(frame, track_id, vtype, frame_idx, dets=None, person_bbox=None, out_dir="logs"):
    vis = frame.copy()
    h, w = vis.shape[:2]
    for d in dets or []:
        x1, y1, x2, y2 = _xyxy(d["bbox"], w, h)
        c = _COLORS.get(d["cls"], (180, 180, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 1)
        cv2.putText(
            vis, f"{_NAMES.get(d['cls'], d['cls'])} {d['conf']:.2f}",
            (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA,
        )
    if person_bbox:
        x1, y1, x2, y2 = _xyxy(person_bbox, w, h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(
        vis, f"{vtype}  id={track_id}  f={frame_idx}",
        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA,
    )
    out = Path(out_dir) / "evidence" / f"{vtype.replace('+', '-')}_{track_id}_{frame_idx:06d}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    return str(out)


def draw_overlay(frame, dets=None, tracks=None, active=None, fall_probs=None):
    """Vẽ bbox đồ vật, bbox track + ID; khung xám nghĩa là không có vi phạm đang hiển thị.
    active: {track_id: "no_vest+fall"}; trả frame mới (không sửa frame gốc)."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    for d in dets or []:
        if d["cls"] == 0:
            continue  # chỉ vẽ bbox người đã qua tracker để không lẫn với detection bị loại
        x1, y1, x2, y2 = _xyxy(d["bbox"], w, h)
        c = _COLORS.get(d["cls"], (180, 180, 180))
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 1)
    for tr in tracks or []:
        tid = tr["track_id"]
        x1, y1, x2, y2 = _xyxy(tr["bbox"], w, h)
        label = f"id={tid}"
        if fall_probs and tid in fall_probs:
            label += f" fall={fall_probs[tid]:.2f}"
        bad = (active or {}).get(tid)
        color = (0, 0, 255) if bad else (190, 190, 190)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3 if bad else 2)
        cv2.putText(vis, label if not bad else f"{label} {bad}", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return vis


def open_video_writer(path, fps, size):
    """Ghi mp4 phát được trong trình duyệt (H.264/avc1) nếu OpenCV có codec, không thì mp4v (cần ffmpeg để xem trong web)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for tag in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*tag), fps, size)
        if wr.isOpened():
            print(f"save-video: {path} (codec {tag})")
            return wr
    return None


def build_m2(args, cfg, aspect=1.0):
    """Dựng M2Runner theo --m2; off -> None. Pose model chỉ nạp khi bộ phân loại cần (tcn)."""
    if args.m2 == "off":
        return None
    from models.fall import load_fall_classifier
    from pipeline.m2_runner import M2Runner
    m2c = {"window_size": cfg.get("temporal", {}).get("window_size", 30), **(cfg.get("m2") or {})}
    if args.m2_every:
        m2c["every"] = args.m2_every
    clf = load_fall_classifier(args.m2, args.m2_weights, m2c, device=args.device)
    pose_fn = None
    if clf.needs_pose:
        from models.pose import UltralyticsPose
        pose_fn = UltralyticsPose(args.pose_model, imgsz=args.imgsz, device=args.device)
    return M2Runner(clf, m2c, pose_fn, aspect=aspect, fall_conf=cfg["thresholds"]["fall_conf"])


def main():
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0=webcam hoặc path video")
    ap.add_argument("--config", default="configs/safety.yaml")
    ap.add_argument("--mock", action="store_true", help="chạy mock không cần model")
    ap.add_argument("--detector", default="", help="path best.pt M1 — có thì inference thật, không thì fallback mock loop")
    ap.add_argument("--telegram-token", default="", help="token bot Telegram (ưu tiên dùng biến TELEGRAM_BOT_TOKEN)")
    ap.add_argument("--telegram-chat", default="", help="chat ID Telegram (hoặc biến TELEGRAM_CHAT_ID)")
    ap.add_argument("--reset-db", action="store_true", help="xóa events.db + ảnh evidence cũ trước khi chạy")
    ap.add_argument("--out-dir", default="logs", help="thư mục ghi events.db + evidence/ (Kaggle: /kaggle/working/logs)")
    ap.add_argument("--device", default="", help="'' = tự chọn (GPU nếu có), 'cpu', '0'...")
    ap.add_argument("--imgsz", type=int, default=640, help="kích thước đầu vào YOLO")
    ap.add_argument("--m1-preprocess", choices=("stretch", "letterbox"), default="stretch",
                    help="stretch giữ hành vi cũ; letterbox giữ tỉ lệ để chạy đối chứng")
    ap.add_argument("--dump-dets", default="", help="ghi detection mỗi frame ra file .jsonl (để tools/sweep_rules.py chạy lại luật, không cần YOLO)")
    ap.add_argument("--m2", default="off", choices=["off", "mock", "heuristic", "tcn"],
                    help="nhánh té ngã M2: off (mặc định, hành vi cũ) | mock | heuristic (w/h bbox) | tcn (cần --m2-weights + pose)")
    ap.add_argument("--m2-weights", default="", help="best_tcn_m2.pt của Năng (cạnh nó cần scaler.npz); mặc định lấy m2.tcn.weights trong YAML")
    ap.add_argument("--pose-model", default="yolov8m-pose.pt", help="YOLO-pose cho --m2 tcn")
    ap.add_argument("--m2-every", type=int, default=0, help="chạy pose mỗi K frame (0 = lấy m2.every trong YAML); frame lẻ lặp lại pose gần nhất")
    ap.add_argument("--m3", choices=("reid", "off"), default="reid",
                    help="reid: TrackTrack + M3 khi có detector thật (mặc định); off: tracker cũ")
    ap.add_argument("--m3-weights", default=DEFAULT_M3_WEIGHTS, help="model ReID .onnx cho M3")
    ap.add_argument("--save-video", default="", help="ghi video overlay (bbox/ID/vi phạm) ra .mp4 để dashboard phát lại")
    args = ap.parse_args()
    telegram_demo = args.mock or args.m2 == "mock" or not args.detector
    token = chat_id = ""
    if not telegram_demo:
        if args.telegram_token or args.telegram_chat:
            token, chat_id = args.telegram_token.strip(), args.telegram_chat.strip()
        else:
            token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
            chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if bool(token) != bool(chat_id):
            ap.error("Telegram cần cả TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID, hoặc cả hai cờ Telegram.")
    sz = args.imgsz
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    print(f"Config: {cfg['thresholds']}")
    zones = cfg.get("zones", {}).get("forbidden", [])
    if not zones:
        print("Zone: not evaluated (no camera polygon configured)")
    m3 = None
    if not args.mock and args.detector and args.m3 == "reid":
        m3 = TrackTrackReID(args.m3_weights)
        print(f"M3: TrackTrack + {args.m3_weights} | device=cpu")
    out_dir = Path(args.out_dir)
    db_path = out_dir / "events.db"
    if args.reset_db:
        for suffix in ("", "-wal", "-shm"):  # WAL tạo thêm file -wal/-shm
            f = Path(str(db_path) + suffix)
            if f.exists():
                f.unlink()
        for old in (out_dir / "evidence").glob("*.jpg"):
            old.unlink()
    db = EventDB(str(db_path))
    n0 = db.count()
    tg = TelegramAlerter(token=token, chat_id=chat_id, mock=telegram_demo or not token)
    cfg_snapshot = {"thresholds": cfg.get("thresholds"), "temporal": cfg.get("temporal"), "zones": {"forbidden": zones}}
    t0, n = time.time(), 0
    if args.mock:
        print("MOCK: 90 frames + RuleEngine + DB + Telegram")
        engine = RuleEngine(cfg, fps=30)
        if args.m2 == "tcn":
            print("--mock không có khung hình/pose: dùng --m2 mock hoặc heuristic")
            db.close()
            return
        if args.save_video:
            print("Lưu ý: --save-video bị bỏ qua ở chế độ --mock")
        m2 = build_m2(args, cfg)
        person = {"cls": 0, "conf": 0.9, "bbox": [0.4, 0.2, 0.6, 0.8]}
        no_h = {"cls": 2, "conf": 0.9, "bbox": [0.45, 0.21, 0.55, 0.32]}
        for i in range(90):
            frame = np.zeros((640, 640, 3), dtype=np.uint8)
            if m2 is not None:  # tracker chỉ chạy 1 lần/frame: track() rồi truyền vào step(tracks=...)
                tracks = engine.track([person, no_h])
                fall_probs = m2.step(frame, tracks, i, engine.tracker.alive_ids)
                out = engine.step([person, no_h], i, fall_probs=fall_probs, tracks=tracks)
            else:
                out = engine.step([person, no_h], i)
            for al in out["alerts"]:
                p = save_evidence(frame, al["track_id"], al["type"], i, [person, no_h], al.get("bbox"), out_dir)
                db.insert(al["track_id"], al["type"], i, 0.90, p, source="mock", video_time_sec=i / 30)
                tg.send(f"VIOLATION {al['type']} track {al['track_id']} frame {i}", p)
            if i % 30 == 0:
                print(f"  frame {i}: tracks={len(out['tracks'])} alerts={out['alerts']}")
            n += 1
        fps = n / max(1e-6, time.time() - t0)
        print(f"Done {n} frames | FPS={fps:.1f} | new_events={db.count()-n0} | evidence in {out_dir / 'evidence'}")
        write_run_meta(out_dir, mode="mock", config=args.config, cfg=cfg_snapshot, frames=n,
                       fps=round(fps, 2), new_events=db.count() - n0, imgsz=None, m2=args.m2, m3="off",
                       tracker="kalman_iou")
        db.close()
        return
    src = 0 if args.source == "0" else args.source
    detector = None
    if args.detector:
        # Import chậm để --mock không cần ultralytics/torch.
        from ultralytics import YOLO
        detector = YOLO(args.detector)
        device = args.device
        if not device:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        print(f"Detector: {args.detector} | device={device}")
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Cannot open source {src}")
        db.close()
        return
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not 1 <= video_fps <= 120:
        video_fps = 30  # webcam/RTSP hay trả 0 -> mặc định 30
    engine = RuleEngine(cfg, fps=video_fps, tracker=m3)
    if args.m2 != "off" and detector is None:
        print("--m2 cần --detector (M1 cho bbox người); bỏ qua M2")
        args.m2 = "off"
    cw, ch = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    m2 = build_m2(args, cfg, aspect=(cw / ch) if cw and ch else 1.0)
    pose_person_conf = m2.pose_person_conf if m2 is not None and m2.pose_fn is not None else 0.0
    writer, recent_alerts = None, {}  # chỉ dùng thời hạn 3s cho cảnh báo ngoài PPE
    if args.save_video:
        writer = open_video_writer(args.save_video, video_fps, (sz, sz))
        if writer is None:
            print(f"Không mở được VideoWriter cho {args.save_video}")
    print(f"Video FPS={video_fps:.1f} -> cooldown {cfg['temporal']['cooldown_sec']}s = {int(cfg['temporal']['cooldown_sec']*video_fps)} frame")
    dump = None
    if args.dump_dets:
        Path(args.dump_dets).parent.mkdir(parents=True, exist_ok=True)
        dump = open(args.dump_dets, "w", encoding="utf-8")
        dump.write(json.dumps({"meta": {"source": str(src), "fps": video_fps, "imgsz": sz,
                                        "detector": args.detector,
                                        "m1_preprocess": args.m1_preprocess if detector is not None else None}}) + "\n")
    n=0
    t_read = t_infer = 0.0
    fall_probs = None
    stretch_m1 = detector is not None and args.m1_preprocess == "stretch"
    needs_square = stretch_m1 or writer is not None or (m2 is not None and m2.pose_fn is not None and not pose_person_conf)
    try:
        while True:
            t1 = time.time()
            ret, frame = cap.read()
            if not ret: break
            square = cv2.resize(frame, (sz, sz)) if needs_square else None
            t_read += time.time() - t1
            if detector is not None:
                t2 = time.time()
                dets = detect_m1(detector, square if stretch_m1 else frame, sz, device)
                t_infer += time.time() - t2
                poses = None
                if pose_person_conf:
                    poses = m2.detect_poses(frame)
                    dets = add_pose_people(dets, poses, pose_person_conf)
                if dump is not None:
                    dump.write(json.dumps({"frame": n, "dets": dets}) + "\n")
                tracks = engine.track(dets, frame)
                if poses is not None:
                    fall_probs = m2.step(frame, tracks, n, engine.tracker.alive_ids, poses=poses)
                elif m2 is not None:
                    fall_probs = m2.step(square if square is not None else frame, tracks, n, engine.tracker.alive_ids)
                out = engine.step(dets, n, fall_probs=fall_probs, tracks=tracks)
                if out["alerts"] and square is None:
                    square = cv2.resize(frame, (sz, sz))
                person_conf = max((d["conf"] for d in dets if d["cls"] == 0), default=0.0)
                for al in out["alerts"]:
                    other = "+".join(vt for vt in al["type"].split("+") if vt not in PPE_TYPES)
                    if writer is not None and other:
                        recent_alerts[al["track_id"]] = (other, n + int(3 * video_fps))
                    p = save_evidence(square, al["track_id"], al["type"], n, dets, al.get("bbox"), out_dir)
                    fb = person_conf
                    if fall_probs and "fall" in al["type"]:
                        fb = fall_probs.get(al["track_id"], person_conf)
                    conf = violation_conf(dets, al["type"], al["bbox"], fb,
                                          owned_ppe=out["ppe_by_track"].get(al["track_id"], ()))
                    db.insert(al["track_id"], al["type"], n, conf, p, source=str(src), video_time_sec=n / video_fps)
                    tg.send(f"VIOLATION {al['type']} track {al['track_id']} frame {n}", p)
                    print(f"  ALERT {al['type']} track={al['track_id']} frame={n}")
            if writer is not None:
                if detector is not None:
                    recent_alerts = {k: v for k, v in recent_alerts.items() if v[1] >= n}
                    labels = {k: v[0] for k, v in recent_alerts.items()}
                    for tid, ppe in out["active_ppe"].items():
                        labels[tid] = ppe + ("+" + labels[tid] if tid in labels else "")
                    vis = draw_overlay(square, dets, out["tracks"], labels, fall_probs)
                else:
                    vis = square
                writer.write(vis)
            n+=1
            if n%30==0:
                print(f"frame {n}: {frame.shape}")
    finally:
        if dump is not None:
            dump.close()
        if writer is not None:
            writer.release()
    cap.release()
    fps = n / max(1e-6, time.time() - t0)
    print(f"Done {n} frames | FPS={fps:.1f} | new_events={db.count()-n0}")
    write_run_meta(
        out_dir, mode="detector" if detector is not None else "no-detector", source=str(src),
        detector=args.detector or None, config=args.config, cfg=cfg_snapshot, imgsz=sz,
        m1_preprocess=args.m1_preprocess if detector is not None else None,
        device=device if detector is not None else None, video_fps=video_fps, frames=n,
        fps=round(fps, 2), new_events=db.count() - n0,
        decode_resize_ms=round(1000 * t_read / n, 2) if n else None,
        inference_ms=round(1000 * t_infer / n, 2) if n else None,
        m2=args.m2, m2_every=m2.every if m2 else None, save_video=args.save_video or None,
        pose_person_conf=pose_person_conf,
        m3="reid" if m3 is not None else "off", m3_weights=args.m3_weights if m3 is not None else None,
        tracker="tracktrack" if m3 is not None else "kalman_iou",
        pose_ms=round(1000 * m2.pose_s / n, 2) if m2 and n else None,
        m2_ms=round(1000 * m2.m2_s / n, 2) if m2 and n else None,
    )
    if n:
        print(f"imgsz={sz} | decode+resize={1000*t_read/n:.1f} ms/frame | inference={1000*t_infer/n:.1f} ms/frame")
    db.close()

if __name__ == "__main__":
    main()
