"""Đo FPS 4 cấu hình (Tuần 8): M1 / M1+Track / full (M1+Track+Luật+M2) / 2 luồng.

Mỗi cấu hình chạy N frame đầu của video (mặc định 900), bỏ 30 frame warm-up. Ghi CSV (nối thêm dòng) + bảng markdown
dựng lại từ toàn bộ CSV. Thời gian từng khâu (ms/frame): decode(+resize), infer (M1), track, rules, pose, m2.
Không bịa số: --mock chỉ để kiểm tra chạy được (không model, dets giả) và ghi gpu='n/a (mock)'.

Ví dụ:
  python tools/bench_fps.py --source ../test_videos/yt_ToF4c00sccE.mp4 --detector results_m1/runs/detect/train-2/weights/best.pt \\
      --modes m1,m1_track,full --m2 heuristic --out-csv reports/fps_tuan08.csv --out-md reports/bang_fps_tuan08.md
  python tools/bench_fps.py ... --two-streams --m2 off     # 2 process cùng chạy đồng thời
  python tools/bench_fps.py --mock --modes m1,m1_track,full --m2 mock --n-frames 200 --out-csv /tmp/b.csv
"""
import argparse, csv, json, os, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COLUMNS = ["mode", "frames", "fps", "decode_ms", "infer_ms", "track_ms", "rules_ms", "pose_ms", "m2_ms",
           "gpu", "commit", "imgsz", "m2", "m2_every", "source", "streams", "fps_total", "label"]
MODES = ("m1", "m1_track", "full")
_MOCK_DETS = [{"cls": 0, "conf": 0.9, "bbox": [0.4, 0.2, 0.6, 0.8]},
              {"cls": 2, "conf": 0.9, "bbox": [0.45, 0.21, 0.55, 0.32]}]


def _resolve_device(device):
    if device:
        return device
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def _make_detect(detector, imgsz, device):
    if detector is None:
        return lambda frame: _MOCK_DETS
    from models.detect import detect_m1
    return lambda frame: detect_m1(detector, frame, imgsz, device)


def _build_m2(m2, cfg, imgsz, device, m2_weights, pose_model, m2_every, aspect):
    if m2 == "off":
        return None
    from models.fall import load_fall_classifier
    from pipeline.m2_runner import M2Runner
    m2c = {"window_size": cfg.get("temporal", {}).get("window_size", 30), **(cfg.get("m2") or {})}
    if m2_every:
        m2c["every"] = m2_every
    clf = load_fall_classifier(m2, m2_weights, m2c, device=device)
    pose_fn = None
    if clf.needs_pose:
        from models.pose import UltralyticsPose
        pose_fn = UltralyticsPose(pose_model, imgsz=imgsz, device=device)
    return M2Runner(clf, m2c, pose_fn, aspect=aspect, fall_conf=cfg["thresholds"]["fall_conf"])


def bench(source, detector, cfg, mode, n_frames=900, warmup=30, imgsz=640, device="", m2="off",
          m2_weights="", pose_model="yolov8m-pose.pt", m2_every=0, barrier=None, m1_preprocess="stretch"):
    """mode in {m1, m1_track, full}. detector: đường dẫn best.pt | đối tượng YOLO | None (mock, dets giả).
    Trả {mode, frames, fps, decode_ms, infer_ms, track_ms, rules_ms, pose_ms, m2_ms, gpu, commit, ...}.
    FPS = frame đo / tổng thời gian các khâu (không tính nạp model, không tính warm-up)."""
    import cv2
    from pipeline.run_meta import git_commit, gpu_name
    if mode not in MODES:
        raise ValueError(f"mode phải thuộc {MODES}")
    mock = detector is None
    if isinstance(detector, str):
        from ultralytics import YOLO
        detector = YOLO(detector)
    if not mock:
        device = _resolve_device(device)
    detect = _make_detect(detector, imgsz, device)

    cap = cv2.VideoCapture(str(source)) if source not in (None, "") else None
    if cap is not None and not cap.isOpened():
        cap = None
    if cap is None and not mock:
        raise RuntimeError(f"Không mở được nguồn video: {source}")
    cw, ch = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap is not None else (0, 0)
    video_fps = (cap.get(cv2.CAP_PROP_FPS) if cap is not None else 0) or 0
    if not 1 <= video_fps <= 120:
        video_fps = 30
    engine = None
    m2r = None
    if mode != "m1":
        from pipeline.postprocess import RuleEngine, add_pose_people
        engine = RuleEngine(cfg, fps=video_fps)
    if mode == "full":
        m2r = _build_m2(m2, cfg, imgsz, device, m2_weights, pose_model, m2_every, (cw / ch) if cw and ch else 1.0)
    else:
        m2 = "off"

    if barrier:  # đồng bộ điểm bắt đầu giữa các process của chế độ 2 luồng
        Path(str(barrier) + f".ready.{os.getpid()}").write_text("1")
        t_wait = time.time()
        while not Path(barrier).exists() and time.time() - t_wait < 300:
            time.sleep(0.05)

    import numpy as np
    stretch_m1 = not mock and m1_preprocess == "stretch"
    pose_person_conf = m2r.pose_person_conf if m2r is not None else 0.0
    needs_square = stretch_m1 or (m2r is not None and m2r.pose_fn is not None and not pose_person_conf)
    sums = dict(decode=0.0, infer=0.0, track=0.0, rules=0.0)
    pose0 = m2r.pose_s if m2r else 0.0
    m2_0 = m2r.m2_s if m2r else 0.0
    measured, total = 0, warmup + n_frames
    for i in range(total):
        t0 = time.perf_counter()
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = np.zeros((imgsz, imgsz, 3), np.uint8)
        square = cv2.resize(frame, (imgsz, imgsz)) if needs_square else None
        t1 = time.perf_counter()
        dets = detect(square if stretch_m1 else frame)
        t2 = time.perf_counter()
        poses = None
        track_start = t2
        if pose_person_conf:
            poses = m2r.detect_poses(frame)
            track_start = time.perf_counter()
            dets = add_pose_people(dets, poses, pose_person_conf)
        tracks = None
        t3 = t2
        if mode in ("m1_track", "full"):
            tracks = engine.track(dets)
            t3 = time.perf_counter()
        t4 = t3
        fall_probs = None
        if mode == "full":
            if m2r is not None:
                pose_frame = frame if poses is not None or square is None else square
                fall_probs = m2r.step(pose_frame, tracks, i, engine.tracker.tracks.keys(), poses=poses)
            t4 = time.perf_counter()
            engine.step(dets, i, fall_probs=fall_probs, tracks=tracks)
        t5 = time.perf_counter()
        if i == warmup - 1:
            pose0 = m2r.pose_s if m2r else 0.0
            m2_0 = m2r.m2_s if m2r else 0.0
        if i >= warmup:
            sums["decode"] += t1 - t0
            sums["infer"] += t2 - t1
            sums["track"] += t3 - track_start
            sums["rules"] += t5 - t4
            measured += 1
    if cap is not None:
        cap.release()
    pose_s = (m2r.pose_s - pose0) if m2r else 0.0
    m2_s = (m2r.m2_s - m2_0) if m2r else 0.0
    wall = sums["decode"] + sums["infer"] + sums["track"] + sums["rules"] + pose_s + m2_s
    ms = lambda v: round(1000 * v / measured, 2) if measured else None
    return {
        "mode": mode, "frames": measured, "fps": round(measured / wall, 2) if measured and wall > 0 else None,
        "decode_ms": ms(sums["decode"]), "infer_ms": ms(sums["infer"]), "track_ms": ms(sums["track"]),
        "rules_ms": ms(sums["rules"]), "pose_ms": ms(pose_s), "m2_ms": ms(m2_s),
        "gpu": ("n/a (mock)" if mock else "cpu" if str(device).lower() == "cpu" else (gpu_name() or "cpu")), "commit": git_commit(),
        "imgsz": imgsz, "m2": m2, "m2_every": (m2r.every if m2r else ""), "source": str(source) if source else "synthetic",
        "streams": 1, "fps_total": "", "label": "",
    }


def write_csv(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


PROVISIONAL_NOTE = "**TẠM – đo trên Quadro T1000 local; số chính thức đo lại trên Kaggle T4**"


def _short_commit(c):
    """Cắt commit còn 10 ký tự nhưng GIỮ hậu tố -dirty (working tree có thay đổi lúc đo)."""
    c = c or ""
    dirty = c.endswith("-dirty")
    base = c[:-len("-dirty")] if dirty else c
    return base[:10] + ("-dirty" if dirty else "")


def render_md(csv_path, md_path, title="Bảng FPS Tuần 8"):
    """Dựng bảng markdown từ toàn bộ CSV (mỗi dòng = một lần đo thật)."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"m1": "M1", "m1_track": "M1+Track", "full": "Full (M1+Track+Luật+M2)", "2_streams": "2 luồng"}
    lines = [f"# {title}", "", PROVISIONAL_NOTE, "",
             "Nguồn: `tools/bench_fps.py` (sinh tự động từ CSV; mỗi dòng là một lần đo thật, bỏ 30 frame warm-up, "
             "FPS = frame / tổng thời gian các khâu, không tính nạp model).", "",
             "| Cấu hình | M2 | GPU | imgsz | Video | Frames | FPS | decode | infer | track | rules | pose | m2 | FPS tổng | commit | ghi chú |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            names.get(r["mode"], r["mode"]), r["m2"], r["gpu"], r["imgsz"], Path(r["source"]).name, r["frames"],
            r["fps"], r["decode_ms"], r["infer_ms"], r["track_ms"], r["rules_ms"], r["pose_ms"], r["m2_ms"],
            r.get("fps_total", ""), _short_commit(r["commit"]), r.get("label", "")))
    if not any("T4" in (r["gpu"] or "") for r in rows):
        lines.append("| (mọi cấu hình) | | Kaggle T4 | | | | chưa đo | | | | | | | | | chưa đo |")
    lines += ["", "Các cột `decode..m2` tính bằng ms/frame (decode gồm resize nếu chạy M1 stretch hoặc pose). Dòng mock (gpu `n/a (mock)`) "
              "chỉ chứng minh script chạy, KHÔNG phải số đo. `m2` = heuristic/mock chỉ tốn vài phần ms; `tcn` có thêm cột pose "
              "(YOLOv8m-pose). Hậu tố `-dirty` ở commit = working tree có thay đổi chưa commit lúc đo.", ""]
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).write_text("\n".join(lines), encoding="utf-8")


def run_two_streams(args, py_args):
    """2 process bench đồng thời (cùng video hoặc --source2); gộp: FPS từng luồng + tổng."""
    tmp = Path(tempfile.mkdtemp(prefix="bench2_"))
    barrier = tmp / "go"
    srcs = [args.source, args.source2 or args.source]
    procs = []
    for k, src in enumerate(srcs):
        out = tmp / f"s{k}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), *py_args, "--source", str(src), "--modes", "full",
               "--child-json", str(out), "--barrier", str(barrier)]
        procs.append((subprocess.Popen(cmd), out))
    t0 = time.time()
    while time.time() - t0 < 600:
        if len(list(tmp.glob("go.ready.*"))) >= 2 or any(p.poll() is not None for p, _ in procs):
            break
        time.sleep(0.1)
    barrier.write_text("go")
    for p, _ in procs:
        p.wait()
    res = []
    for p, out in procs:
        if p.returncode != 0 or not out.exists():
            raise RuntimeError("một process của chế độ 2 luồng thất bại")
        res.append(json.loads(out.read_text(encoding="utf-8")))
    total = round(sum(r["fps"] for r in res), 2)
    rows = []
    for k, r in enumerate(res):
        r.update(mode="2_streams", streams=2, fps_total=total, label=f"luồng {k + 1}/2")
        rows.append(r)
    return rows


def main():
    for stream in (sys.stdout, sys.stderr):  # console Windows (cp932/cp1252) không in được tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="", help="video đầu vào (bỏ trống + --mock = frame đen)")
    ap.add_argument("--source2", default="", help="video thứ 2 cho --two-streams (mặc định = --source)")
    ap.add_argument("--detector", default="", help="best.pt của M1")
    ap.add_argument("--config", default=str(ROOT / "configs" / "safety.yaml"))
    ap.add_argument("--modes", default="m1,m1_track,full")
    ap.add_argument("--n-frames", type=int, default=900)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--m1-preprocess", choices=("stretch", "letterbox"), default="stretch")
    ap.add_argument("--device", default="")
    ap.add_argument("--m2", default="off", choices=["off", "mock", "heuristic", "tcn"])
    ap.add_argument("--m2-weights", default="")
    ap.add_argument("--pose-model", default="yolov8m-pose.pt")
    ap.add_argument("--m2-every", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="không model: dets giả, chỉ kiểm tra script chạy")
    ap.add_argument("--two-streams", action="store_true", help="thêm cấu hình 2 luồng (2 process, mode full)")
    ap.add_argument("--label", default="", help="ghi chú (vd 'Laptop T1000', 'Kaggle T4')")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--child-json", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    ap.add_argument("--barrier", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not args.mock and not args.detector:
        ap.error("cần --detector (hoặc --mock để kiểm tra script)")
    detector = None
    if not args.mock:
        from ultralytics import YOLO
        detector = YOLO(args.detector)

    common = dict(n_frames=args.n_frames, warmup=args.warmup, imgsz=args.imgsz, device=args.device, m2=args.m2,
                  m2_weights=args.m2_weights, pose_model=args.pose_model, m2_every=args.m2_every,
                  m1_preprocess=args.m1_preprocess)
    if hasattr(args, "child_json"):  # chạy như tiến trình con của --two-streams
        r = bench(args.source, detector, cfg, "full", barrier=args.barrier, **common)
        Path(args.child_json).write_text(json.dumps(r, default=str), encoding="utf-8")
        return

    label = args.label
    if not args.mock:
        label = f"{label} M1={args.m1_preprocess}".strip()
    rows = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        r = bench(args.source, detector, cfg, mode, **common)
        r["label"] = label
        rows.append(r)
        print(f"{mode:9s} frames={r['frames']} FPS={r['fps']} | decode={r['decode_ms']} infer={r['infer_ms']} "
              f"track={r['track_ms']} rules={r['rules_ms']} pose={r['pose_ms']} m2={r['m2_ms']} ms/frame")
    if args.two_streams:
        child_args = ["--detector", args.detector, "--config", args.config, "--n-frames", str(args.n_frames),
                       "--warmup", str(args.warmup), "--imgsz", str(args.imgsz),
                       "--m1-preprocess", args.m1_preprocess, "--m2", args.m2,
                      "--m2-weights", args.m2_weights, "--pose-model", args.pose_model,
                      "--m2-every", str(args.m2_every)]
        if args.device:
            child_args += ["--device", args.device]
        if args.mock:
            child_args += ["--mock"]
        two = run_two_streams(args, child_args)
        for r in two:
            r["label"] = (label + " " + r["label"]).strip()
            print(f"2 luồng: {r['label']} FPS={r['fps']} (tổng {r['fps_total']})")
        rows += two
    if args.out_csv:
        write_csv(args.out_csv, rows)
        if args.out_md:
            render_md(args.out_csv, args.out_md)


if __name__ == "__main__":
    main()
