"""M2 end-to-end (không model): M2Runner + RuleEngine và stream.py --mock --m2 mock."""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from models.fall import MockFallClassifier, HeuristicFallClassifier
from pipeline import stream
from pipeline.m2_runner import M2Runner
from pipeline.postprocess import RuleEngine, add_pose_people

CFG = yaml.safe_load((ROOT / "configs" / "safety.yaml").read_text(encoding="utf-8"))
PERSON = {"cls": 0, "conf": 0.9, "bbox": [0.4, 0.2, 0.6, 0.8]}


def run_stream(tmp_path, *flags):
    out = tmp_path / "logs"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "pipeline" / "stream.py"), "--mock",
                        "--config", str(ROOT / "configs" / "safety.yaml"), "--out-dir", str(out), "--reset-db",
                        *flags], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    con = sqlite3.connect(out / "events.db")
    rows = con.execute("SELECT violation_type, frame_idx, track_id FROM events ORDER BY id").fetchall()
    con.close()
    return rows, r.stdout


def test_stream_mock_no_flag_exactly_one_event(tmp_path):
    rows, _ = run_stream(tmp_path)
    assert len(rows) == 1 and rows[0][0] == "no_helmet"


def test_stream_mock_m2_off_same_as_default(tmp_path):
    rows, _ = run_stream(tmp_path, "--m2", "off")
    assert [r[0] for r in rows] == ["no_helmet"]


def test_stream_mock_m2_mock_emits_one_fall(tmp_path):
    rows, _ = run_stream(tmp_path, "--m2", "mock")
    falls = [r for r in rows if "fall" in r[0].split("+")]
    assert len(falls) == 1, rows
    w, nf = CFG["temporal"]["window_size"], CFG["temporal"]["fall_frames"]
    # buffer đầy ở frame index w-1 (0-based); cần thêm nf-1 frame xác nhận
    assert falls[0][1] >= w - 1 + nf - 1, falls


def test_stream_mock_m2_mock_total_events_bounded(tmp_path):
    rows, _ = run_stream(tmp_path, "--m2", "mock")
    assert len(rows) <= 2  # 1 no_helmet + 1 fall (cooldown 60s chặn lặp trong 90 frame)


def test_stream_mock_m2_tcn_without_pose_does_not_crash(tmp_path):
    rows, _ = run_stream(tmp_path, "--m2", "tcn")
    assert rows == []


def test_stream_mock_m2_heuristic_no_fall_for_standing(tmp_path):
    rows, _ = run_stream(tmp_path, "--m2", "heuristic")
    assert not any("fall" in r[0] for r in rows)


def test_stream_invalid_m2_rejected(tmp_path):
    r = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "pipeline" / "stream.py"), "--mock",
                        "--out-dir", str(tmp_path / "l"), "--m2", "bogus"], capture_output=True, cwd=str(ROOT))
    assert r.returncode != 0


# ---- M2Runner trực tiếp
def _run(clf, n, every=1, dets_fn=None):
    eng = RuleEngine(CFG, fps=30)
    r = M2Runner(clf, {"window_size": 30, "every": every}, pose_fn=None if not clf.needs_pose else (lambda f: []))
    events, ready_at = [], None
    for i in range(n):
        d = dets_fn(i) if dets_fn else [PERSON]
        tr = eng.track(d)
        probs = r.step(np.zeros((8, 8, 3), np.uint8), tr, i, eng.tracker.tracks.keys())
        if probs and ready_at is None:
            ready_at = i
        events += [(i, a["type"]) for a in eng.step(d, i, fall_probs=probs, tracks=tr)["alerts"]]
    return events, ready_at


def test_runner_ready_after_30_frames_and_one_fall():
    ev, ready_at = _run(MockFallClassifier(0.9), 60)
    assert ready_at == 29
    assert [t for _, t in ev if "fall" in t] == ["fall"]


def test_fall_confirmation_restarts_after_a_frame_without_the_track():
    eng = RuleEngine(CFG, fps=30)
    track = {"track_id": 1, "bbox": PERSON["bbox"]}
    alerts = []
    for frame in range(13):
        tracks = [] if frame == 4 else [track]
        result = eng.step([PERSON], frame, fall_probs={1: 0.99}, tracks=tracks)
        alerts.extend(a["frame"] for a in result["alerts"] if "fall" in a["type"].split("+"))
    assert alerts == [12]


def test_runner_not_ready_before_30():
    _, ready_at = _run(MockFallClassifier(0.9), 29)
    assert ready_at is None


def test_runner_heuristic_lying_person_falls():
    lying = {"cls": 0, "conf": 0.9, "bbox": [0.1, 0.5, 0.7, 0.7]}
    ev, _ = _run(HeuristicFallClassifier(), 60, dets_fn=lambda i: [lying])
    assert any("fall" in t for _, t in ev)


class _PoseClf(MockFallClassifier):
    needs_pose = True


@pytest.mark.parametrize(
    ("motion", "expected"),
    [("static", 0.0), ("climb", 0.0), ("ascending", 0.0), ("drop", 0.99), ("tilt", 0.99)],
)
def test_tcn_motion_filter_keeps_window_and_requires_downward_posture_change(motion, expected):
    def predict_pose(frame_idx):
        before = frame_idx < 19
        box = [0.4, 0.15, 0.6, 0.75]
        hip_y = 0.49
        shoulder_y = 0.29
        hip_x = shoulder_x = 0.50
        if not before:
            if motion == "drop":
                box = [0.37, 0.49, 0.63, 0.80]
                hip_y, shoulder_y = 0.65, 0.56
            elif motion == "climb":
                box = [0.4, 0.28, 0.6, 0.88]
                hip_y, shoulder_y = 0.62, 0.42
            elif motion == "ascending":
                box = [0.4, 0.10, 0.6, 0.45]
                hip_y, shoulder_y = 0.33, 0.26
            elif motion == "tilt":
                hip_x, shoulder_x = 0.56, 0.44
                hip_y, shoulder_y = 0.54, 0.54
        kp = np.zeros((17, 3), np.float32)
        kp[5:7] = shoulder_x, shoulder_y, 0.9
        kp[11:13] = hip_x, hip_y, 0.9
        return [{"bbox": box, "kp": kp}]

    runner = M2Runner(_PoseClf(0.99), {"fall_motion_drop": 0.12}, pose_fn=predict_pose)
    for frame_idx in range(30):
        bbox = predict_pose(frame_idx)[0]["bbox"]
        result = runner.step(frame_idx, [{"track_id": 1, "bbox": bbox}], frame_idx, {1})
    assert result == {1: expected}
    assert runner.raw_fall_probs == {1: 0.99}


def test_pose_people_add_distinct_people_without_changing_ppe():
    duplicate = {"bbox": [0.41, 0.24, 0.58, 0.68], "conf": 0.91}
    new = {"bbox": [0.72, 0.21, 0.91, 0.82], "conf": 0.85}
    weak = {"bbox": [0.03, 0.1, 0.16, 0.6], "conf": 0.49}
    ppe = {"cls": 1, "bbox": [0.75, 0.22, 0.86, 0.31], "conf": 0.9}
    original = [PERSON, ppe]
    augmented = add_pose_people(original, [weak, new, duplicate, {**new, "conf": 0.8}], conf=0.5)
    assert original == [PERSON, ppe]
    assert augmented == [PERSON, ppe, {**new, "cls": 0, "source": "pose"}]


def test_stream_tcn_uses_native_pose_once_and_feeds_added_person_to_m2(tmp_path, monkeypatch):
    native = np.zeros((72, 128, 3), dtype=np.uint8)
    video = iter([(True, native), (False, None)])
    cap = SimpleNamespace(isOpened=lambda: True, get=lambda _: 30,
                          read=lambda: next(video), release=lambda: None)
    pose = {**PERSON, "kp": [[0.5, 0.5, 0.9]] * 17}
    images_seen = []

    def predict_pose(image):
        images_seen.append(image)
        return [pose]

    runner = M2Runner(_PoseClf(0.9), {"window_size": 1, "pose_person_conf": 0.5}, pose_fn=predict_pose)
    monkeypatch.setattr(stream, "build_m2", lambda *_, **__: runner)
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(stream, "detect_m1", lambda *_: [])
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: object()))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({**CFG, "m2": {**CFG["m2"], "pose_person_conf": 0.5}}), encoding="utf-8")
    dump = tmp_path / "dets.jsonl"
    monkeypatch.setattr(sys, "argv", ["stream.py", "--source", "video.mp4", "--detector", "best.pt",
                                      "--device", "cpu", "--m2", "tcn", "--m3", "off", "--config", str(config),
                                      "--dump-dets", str(dump), "--out-dir", str(tmp_path)])

    stream.main()

    assert len(images_seen) == 1 and images_seen[0] is native
    assert runner.buffer.ready().keys() == {1}
    det = json.loads(dump.read_text(encoding="utf-8").splitlines()[1])["dets"][0]
    assert det == {**PERSON, "source": "pose"}


def test_runner_every_2_still_ready_and_pose_only_even_frames():
    calls = {"n": 0}
    kp = [[0.5, 0.5, 0.9]] * 17

    def pose_fn(frame):
        calls["n"] += 1
        return [{"bbox": PERSON["bbox"], "kp": kp}]
    eng = RuleEngine(CFG, fps=30)
    r = M2Runner(_PoseClf(0.9), {"window_size": 30, "every": 2}, pose_fn=pose_fn)
    ready_at = None
    for i in range(40):
        tr = eng.track([PERSON])
        p = r.step(np.zeros((8, 8, 3), np.uint8), tr, i, eng.tracker.tracks.keys())
        if p and ready_at is None:
            ready_at = i
    assert ready_at == 29
    assert calls["n"] == 20


def test_runner_needs_pose_without_pose_fn_raises():
    with pytest.raises(ValueError):
        M2Runner(_PoseClf(0.9), {})


def test_runner_drops_dead_tracks():
    eng = RuleEngine(CFG, fps=30)
    r = M2Runner(MockFallClassifier(0.9), {})
    for i in range(5):
        tr = eng.track([PERSON])
        r.step(np.zeros((8, 8, 3), np.uint8), tr, i, eng.tracker.tracks.keys())
    assert r.buffer.buf
    r.buffer.drop(set())
    assert not r.buffer.buf


def test_no_m2_never_fall():
    eng = RuleEngine(CFG, fps=30)
    t = []
    for i in range(60):
        t += [a["type"] for a in eng.step([PERSON], i)["alerts"]]
    assert not any("fall" in x for x in t)
