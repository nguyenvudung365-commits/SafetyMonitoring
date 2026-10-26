"""PoseBuffer + match_poses_to_tracks + RuleEngine.track/step(tracks=) theo tiêu chí chấp nhận tuần 8-10."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline.pose_buffer import PoseBuffer, match_poses_to_tracks
from pipeline.postprocess import RuleEngine

BB = [0.4, 0.2, 0.6, 0.8]


def kp(v=0.5, c=0.9):
    a = np.full((17, 3), v, np.float32)
    a[:, 2] = c
    return a


def test_ready_empty_before_window():
    b = PoseBuffer(window=30)
    for _ in range(29):
        b.push(1, kp(), BB)
    assert b.ready() == {}


def test_ready_one_entry_at_30_with_shapes():
    b = PoseBuffer(window=30)
    for _ in range(30):
        b.push(1, kp(), BB)
    r = b.ready()
    assert list(r) == [1]
    k, bb = r[1]
    assert k.shape == (30, 17, 3) and bb.shape == (30, 4)


def test_window_keeps_last_30_only():
    b = PoseBuffer(window=30)
    for i in range(45):
        b.push(1, kp(i / 100), BB)
    k, _ = b.ready()[1]
    assert k.shape[0] == 30 and k[0, 0, 0] == pytest.approx(0.15)


def test_missing_over_30_percent_excluded():
    b = PoseBuffer(window=30, min_valid_ratio=0.7)
    for i in range(30):
        b.push(1, None if 5 <= i < 14 else kp(), BB)  # 9 thiếu = 30% -> còn hợp lệ
    assert 1 in b.ready()
    b2 = PoseBuffer(window=30, min_valid_ratio=0.7)
    for i in range(30):
        b2.push(1, None if 5 <= i < 15 else kp(), BB)  # 10 thiếu = 33% > 30%
    assert 1 not in b2.ready()


def test_missing_le_30_percent_interpolated_linearly():
    b = PoseBuffer(window=30)
    for i in range(30):
        if i == 10:
            b.push(1, None, BB)
        else:
            b.push(1, kp(0.2 if i < 10 else 0.6), BB)
    k, _ = b.ready()[1]
    assert 0.2 < k[10, 0, 0] < 0.6
    assert k[10, 0, 0] == pytest.approx(0.4, abs=1e-5)


def test_missing_multiple_frames_between_values():
    b = PoseBuffer(window=30)
    for i in range(30):
        if 10 <= i <= 12:
            b.push(1, None, BB)
        else:
            b.push(1, kp(0.1 if i < 10 else 0.5), BB)
    k, _ = b.ready()[1]
    seg = k[10:13, 0, 0]
    assert np.all(np.diff(seg) > 0) and 0.1 < seg[0] and seg[-1] < 0.5


def test_drop_removes_other_tracks():
    b = PoseBuffer(window=30)
    for _ in range(30):
        b.push(1, kp(), BB)
        b.push(2, kp(), BB)
        b.push(3, kp(), BB)
    b.drop({1})
    assert list(b.ready()) == [1]


def test_buffer_keeps_numpy_copy_not_reference():
    b = PoseBuffer(window=2)
    a = kp()
    b.push(1, a, BB)
    a[:] = 99
    b.push(1, kp(), BB)
    k, _ = b.ready()[1]
    assert k.max() < 5


def test_push_accepts_list_kp():
    b = PoseBuffer(window=1)
    b.push(1, [[0.1, 0.2, 0.9]] * 17, BB)
    assert b.ready()[1][0].shape == (1, 17, 3)


def test_all_missing_not_ready():
    b = PoseBuffer(window=5)
    for _ in range(5):
        b.push(1, None, BB)
    assert b.ready() == {}


# ---- match_poses_to_tracks
def test_match_prefers_higher_iou():
    tracks = [{"track_id": 10, "bbox": [0.0, 0.0, 0.5, 0.5]}, {"track_id": 20, "bbox": [0.3, 0.0, 0.8, 0.5]}]
    pose = {"bbox": [0.0, 0.0, 0.45, 0.5], "kp": kp().tolist()}
    m = match_poses_to_tracks([pose], tracks, 0.3)
    assert list(m) == [10]


def test_match_below_threshold_no_assign():
    tracks = [{"track_id": 1, "bbox": [0, 0, 0.2, 0.2]}]
    pose = {"bbox": [0.15, 0.15, 0.5, 0.5], "kp": kp().tolist()}
    assert match_poses_to_tracks([pose], tracks, 0.3) == {}


def test_match_one_pose_one_track():
    tracks = [{"track_id": 1, "bbox": [0, 0, 0.5, 0.5]}, {"track_id": 2, "bbox": [0.01, 0, 0.5, 0.5]}]
    pose = {"bbox": [0, 0, 0.5, 0.5], "kp": kp().tolist()}
    m = match_poses_to_tracks([pose], tracks, 0.3)
    assert len(m) == 1 and 1 in m


def test_match_two_poses_not_same_track():
    tracks = [{"track_id": 1, "bbox": [0, 0, 0.5, 0.5]}]
    poses = [{"bbox": [0, 0, 0.5, 0.5], "kp": kp().tolist()}, {"bbox": [0, 0, 0.48, 0.5], "kp": kp().tolist()}]
    m = match_poses_to_tracks(poses, tracks, 0.3)
    assert list(m) == [1] and m[1] is poses[0]


def test_match_empty_inputs():
    assert match_poses_to_tracks([], [{"track_id": 1, "bbox": [0, 0, 1, 1]}]) == {}
    assert match_poses_to_tracks([{"bbox": [0, 0, 1, 1], "kp": []}], []) == {}


def test_match_iou_08_vs_04_assigns_A():
    A = {"track_id": 1, "bbox": [0.0, 0.0, 0.5, 1.0]}
    B = {"track_id": 2, "bbox": [0.3, 0.0, 0.8, 1.0]}
    pose = {"bbox": [0.0, 0.0, 0.4, 1.0], "kp": kp().tolist()}  # IoU(A)=0.8, IoU(B)=0.1/0.8=0.125 -> chỉ A
    m = match_poses_to_tracks([pose], [B, A], 0.3)
    assert list(m) == [1]


# ---- RuleEngine.track / step(tracks=)
def _cfg():
    return yaml.safe_load((ROOT / "configs" / "safety.yaml").read_text(encoding="utf-8"))


def _dets(i):
    p = {"cls": 0, "conf": 0.9, "bbox": [0.4, 0.2, 0.6, 0.8]}
    nh = {"cls": 2, "conf": 0.9, "bbox": [0.45, 0.21, 0.55, 0.32]}
    return [p, nh]


def test_step_with_precomputed_tracks_equals_legacy():
    e1, e2 = RuleEngine(_cfg(), fps=30), RuleEngine(_cfg(), fps=30)
    seen = []
    for i in range(60):
        d = _dets(i)
        a = e1.step(d, i)
        b = e2.step(d, i, tracks=e2.track(d))
        assert a["alerts"] == b["alerts"]
        assert a["tracks"] == b["tracks"]
        seen += a["alerts"]
    assert seen  # có ít nhất 1 alert để phép so sánh có ý nghĩa


def test_step_with_tracks_does_not_run_tracker_twice():
    e = RuleEngine(_cfg(), fps=30)
    calls = {"n": 0}
    orig = e.tracker.update

    def counted(x):
        calls["n"] += 1
        return orig(x)
    e.tracker.update = counted
    d = _dets(0)
    tr = e.track(d)
    e.step(d, 0, tracks=tr)
    assert calls["n"] == 1


def test_step_without_tracks_runs_tracker_once():
    e = RuleEngine(_cfg(), fps=30)
    calls = {"n": 0}
    orig = e.tracker.update

    def counted(x):
        calls["n"] += 1
        return orig(x)
    e.tracker.update = counted
    e.step(_dets(0), 0)
    assert calls["n"] == 1


def test_fall_probs_none_never_emits_fall():
    e = RuleEngine(_cfg(), fps=30)
    types = []
    for i in range(60):
        types += [a["type"] for a in e.step(_dets(i), i)["alerts"]]
    assert not any("fall" in t for t in types)


def test_fall_merged_with_ppe_same_frame():
    e = RuleEngine(_cfg(), fps=30)
    types = []
    for i in range(60):
        d = _dets(i)
        tr = e.track(d)
        # no_helmet xác nhận ở frame 14 (15 frame); fall bật từ frame 7 -> xác nhận cũng ở frame 14 (8 frame)
        probs = {t["track_id"]: 0.95 for t in tr} if i >= 7 else {}
        types += [a["type"] for a in e.step(d, i, fall_probs=probs, tracks=tr)["alerts"]]
    assert "no_helmet+fall" in types, types
