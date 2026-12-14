import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import stream


@pytest.mark.parametrize("flags, m3_enabled", [([], True), (["--m3", "off"], False)])
def test_m3_real_stream_shares_track_ids_with_rules_and_m2(tmp_path, monkeypatch, flags, m3_enabled):
    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    bbox = [0.4, 0.2, 0.6, 0.8]
    detections = [
        {"cls": 0, "conf": 0.9, "bbox": bbox},
        {"cls": 0, "conf": 0.6, "bbox": bbox.copy()},
        {"cls": 2, "conf": 0.9, "bbox": [0.45, 0.21, 0.55, 0.32]},
    ]
    video = iter([(True, frame)] * 20 + [(False, None)])
    cap = SimpleNamespace(isOpened=lambda: True, get=lambda _: 30,
                          read=lambda: next(video), release=lambda: None)
    m3_frames = []

    class FakeReID:
        max_lost = 30
        alive_ids = {42}

        def __init__(self, weights):
            assert weights == "yolo26n-reid.onnx"

        def update_people(self, people, image):
            assert image is frame
            assert people == detections[:1]
            m3_frames.append(image)
            return [{"track_id": 42, "bbox": people[0]["bbox"]}]

    tid = 42 if m3_enabled else 1

    def check_m2(_, tracks, __, alive_ids):
        assert list(alive_ids) == [tid]
        assert tracks == [{"track_id": tid, "bbox": bbox}]
        return {}

    monkeypatch.setattr(stream, "TrackTrackReID", FakeReID, raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: object()))
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda _: cap)
    monkeypatch.setattr(stream, "detect_m1", lambda *_: detections)
    monkeypatch.setattr(stream, "build_m2", lambda *_, **__: SimpleNamespace(
        pose_fn=None, step=check_m2, every=1, pose_s=0, m2_s=0))
    monkeypatch.setattr(sys, "argv", ["stream.py", "--source", "video.mp4", "--detector", "best.pt",
                                     "--device", "cpu", "--m2", "mock", "--out-dir", str(tmp_path),
                                     "--config", str(ROOT / "configs/safety.yaml"), *flags])

    stream.main()

    assert len(m3_frames) == (20 if m3_enabled else 0)
    with sqlite3.connect(tmp_path / "events.db") as db:
        assert db.execute("SELECT track_id, violation_type FROM events").fetchall() == [(tid, "no_helmet")]
    meta = json.loads((tmp_path / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["m3"] == ("reid" if m3_enabled else "off")
    assert meta["tracker"] == ("tracktrack" if m3_enabled else "kalman_iou")


def test_reid_keeps_full_person_and_nearby_worker_without_a_new_id_for_a_crop(monkeypatch):
    from ultralytics.trackers.utils import reid
    from rules.safety_rules import load_config
    from tracking.reid import TrackTrackReID

    monkeypatch.setattr(reid, "build_encoder", lambda *args, **kwargs: None)
    tracker = TrackTrackReID()
    engine = stream.RuleEngine(load_config(ROOT / "configs/safety.yaml"), tracker=tracker)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    full = {"cls": 0, "conf": 0.61, "bbox": [0.359, 0.0, 0.465, 0.452]}
    crop = {"cls": 0, "conf": 0.77, "bbox": [0.359, 0.0, 0.461, 0.265]}
    neighbor = {"cls": 0, "conf": 0.69, "bbox": [0.30, 0.017, 0.407, 0.361]}
    invalid = {"cls": 0, "conf": 0.99, "bbox": [0.10, 0.0, 0.10, 0.40]}

    initial = engine.track([full, invalid, neighbor], frame)
    ids = {tuple(t["bbox"]): t["track_id"] for t in initial}
    assert set(ids) == {tuple(full["bbox"]), tuple(neighbor["bbox"])}

    for _ in range(5):
        visible = engine.track([crop, neighbor, full], frame)
        assert {tuple(t["bbox"]): t["track_id"] for t in visible} == ids

    assert engine.track([], frame) == []
    assert set(ids.values()) <= tracker.alive_ids
    assert {tuple(t["bbox"]): t["track_id"] for t in engine.track([full, neighbor], frame)} == ids
