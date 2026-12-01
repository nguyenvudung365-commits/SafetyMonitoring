"""Kiểm thử thay đổi vòng 3: --save-video, M2Runner vắng track, WS Origin, bench_fps md, safety_rules import im lặng."""
import asyncio
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

BB = [0.4, 0.2, 0.6, 0.8]


# ---------- (1) --save-video ----------
def test_draw_overlay_pure_and_marks_violation():
    from pipeline.stream import draw_overlay
    frame = np.zeros((200, 200, 3), np.uint8)
    orig = frame.copy()
    tracks = [{"track_id": 7, "bbox": BB}]
    vis = draw_overlay(frame, [{"cls": 2, "conf": 0.9, "bbox": [0.1, 0.1, 0.2, 0.2]}], tracks,
                       {7: "no_vest+fall"}, {7: 0.91})
    assert np.array_equal(frame, orig), "không được sửa frame gốc"
    assert vis.shape == frame.shape and vis.dtype == np.uint8
    assert vis.any()
    # cạnh trái bbox (x=80) có màu đỏ BGR (0,0,255) khi vi phạm
    assert tuple(vis[100, 80]) == (0, 0, 255)
    neutral = draw_overlay(frame, None, tracks, None, None)
    assert tuple(neutral[100, 80]) == (190, 190, 190)
    raw_person = {"cls": 0, "conf": 0.6, "bbox": [0.1, 0.1, 0.3, 0.7]}
    assert np.array_equal(draw_overlay(frame, [raw_person], tracks), neutral)
    assert np.array_equal(draw_overlay(frame), frame)  # không gì để vẽ


def test_video_writer_roundtrip_frame_count(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from pipeline.stream import draw_overlay, open_video_writer
    out = tmp_path / "sub" / "o.mp4"  # thư mục cha chưa tồn tại
    sz, n = 64, 12
    wr = open_video_writer(out, 10, (sz, sz))
    if wr is None:
        pytest.skip("OpenCV local không có codec mp4 (avc1/mp4v) - open_video_writer trả None")
    for i in range(n):
        f = np.full((sz, sz, 3), i * 10, np.uint8)
        wr.write(draw_overlay(f, None, [{"track_id": 1, "bbox": BB}], {1: "fall"}))
    wr.release()
    assert out.exists() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    cnt = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        assert fr.shape == (sz, sz, 3)
        cnt += 1
    cap.release()
    assert cnt == n


def test_open_video_writer_does_not_raise(tmp_path):
    from pipeline.stream import open_video_writer
    wr = open_video_writer(tmp_path / "x.mp4", 30, (32, 32))
    assert wr is None or wr.isOpened()
    if wr:
        wr.release()


# ---------- (2) M2Runner: id sống nhưng vắng trong tracks ----------
class FakeClf:
    needs_pose = True
    window = 4
    aspect = 1.0

    def predict_batch(self, seqs):
        return {t: 0.0 for t in seqs}


def _kp():
    return np.full((17, 3), 0.5, np.float32)


def make_runner(every=1):
    from pipeline.m2_runner import M2Runner
    state = {"poses": []}
    r = M2Runner(FakeClf(), {"window_size": 4, "every": every, "min_valid_ratio": 0.5},
                 pose_fn=lambda fr: state["poses"])
    return r, state


def test_absent_alive_id_gets_none_with_nearest_bbox():
    r, st = make_runner()
    st["poses"] = [{"bbox": BB, "kp": _kp()}]
    r.step(None, [{"track_id": 1, "bbox": BB}], 0, {1})
    r.step(None, [], 1, {1})
    d = r.buffer.buf[1]
    assert len(d) == 2
    assert d[-1][0] is None
    assert np.allclose(d[-1][1], BB)
    r.step(None, [], 2, {1})
    assert len(r.buffer.buf[1]) == 3 and r.buffer.buf[1][-1][0] is None


def test_absent_id_uses_latest_bbox_not_first():
    r, st = make_runner()
    b2 = [0.1, 0.1, 0.3, 0.5]
    st["poses"] = [{"bbox": BB, "kp": _kp()}]
    r.step(None, [{"track_id": 1, "bbox": BB}], 0, {1})
    st["poses"] = [{"bbox": b2, "kp": _kp()}]
    r.step(None, [{"track_id": 1, "bbox": b2}], 1, {1})
    r.step(None, [], 2, {1})
    assert np.allclose(r.buffer.buf[1][-1][1], b2)


def test_dead_id_not_pushed_and_dropped():
    r, st = make_runner()
    st["poses"] = [{"bbox": BB, "kp": _kp()}]
    r.step(None, [{"track_id": 1, "bbox": BB}], 0, {1})
    r.step(None, [], 1, set())
    assert 1 not in r.buffer.buf and 1 not in r.last


def test_never_seen_alive_id_ignored():
    r, _ = make_runner()
    r.step(None, [], 0, {99})
    assert 99 not in r.buffer.buf


def test_absent_id_with_every_gt1_no_stale_pose_reuse():
    r, st = make_runner(every=3)
    st["poses"] = [{"bbox": BB, "kp": _kp()}]
    r.step(None, [{"track_id": 1, "bbox": BB}], 0, {1})
    r.step(None, [], 1, {1})
    assert 1 not in r.last
    r.step(None, [{"track_id": 1, "bbox": BB}], 2, {1})
    assert r.buffer.buf[1][-1][0] is None


def test_gap_still_ready_when_valid_ratio_ok():
    r, st = make_runner()
    st["poses"] = [{"bbox": BB, "kp": _kp()}]
    tr = [{"track_id": 1, "bbox": BB}]
    r.step(None, tr, 0, {1})
    r.step(None, tr, 1, {1})
    r.step(None, [], 2, {1})
    probs = r.step(None, tr, 3, {1})
    assert 1 in probs


# ---------- (3) WebSocket Origin ----------
class FakeWS:
    def __init__(self, headers):
        self.headers = headers
        self.closed = None
        self.accepted = False

    async def close(self, code=1000):
        self.closed = code

    async def accept(self):
        self.accepted = True


@pytest.fixture
def appmod(monkeypatch):
    pytest.importorskip("fastapi")
    import api.app as m
    monkeypatch.delenv("WS_ALLOWED_ORIGINS", raising=False)
    return m


def test_origin_absent_ok(appmod):
    assert appmod._origin_ok(FakeWS({"host": "a:8000"})) is True


def test_origin_same_host_ok(appmod):
    assert appmod._origin_ok(FakeWS({"origin": "http://a:8000", "host": "a:8000"}))


def test_origin_other_host_rejected(appmod):
    assert not appmod._origin_ok(FakeWS({"origin": "http://evil.com", "host": "a:8000"}))
    assert not appmod._origin_ok(FakeWS({"origin": "http://a:9999", "host": "a:8000"}))
    assert not appmod._origin_ok(FakeWS({"origin": "http://a:8000.evil.com", "host": "a:8000"}))


def test_origin_allowlist(appmod, monkeypatch):
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://ok.com/, http://x:1 ,")
    h = {"host": "a:8000"}
    assert appmod._origin_ok(FakeWS({**h, "origin": "https://ok.com"}))
    assert appmod._origin_ok(FakeWS({**h, "origin": "https://ok.com/"}))
    assert appmod._origin_ok(FakeWS({**h, "origin": "http://x:1"}))
    assert not appmod._origin_ok(FakeWS({**h, "origin": "https://other.com"}))


def test_ws_events_closes_1008_on_bad_origin(appmod):
    ws = FakeWS({"origin": "http://evil.com", "host": "a:8000"})
    asyncio.run(appmod.ws_events(ws, after_id=None, vtype=None, source=None))
    assert ws.closed == 1008 and not ws.accepted


def test_ws_testclient_bad_origin_rejected_good_accepted(appmod, tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect
    from storage.events import EventDB
    EventDB(str(tmp_path / "e.db")).close()
    monkeypatch.setattr(appmod, "DB_PATH", str(tmp_path / "e.db"))
    c = TestClient(appmod.app)
    with pytest.raises(WebSocketDisconnect) as ei:
        with c.websocket_connect("/ws/events", headers={"origin": "http://evil.com"}):
            pass
    assert ei.value.code == 1008
    with c.websocket_connect("/ws/events", headers={"origin": "http://testserver"}):
        pass
    with c.websocket_connect("/ws/events"):
        pass


# ---------- (4) bench_fps ----------
def test_short_commit_keeps_dirty():
    import bench_fps as b
    assert b._short_commit("0123456789abcdef-dirty") == "0123456789-dirty"
    assert b._short_commit("0123456789abcdef") == "0123456789"
    assert b._short_commit("abc-dirty") == "abc-dirty"
    assert b._short_commit("") == "" and b._short_commit(None) == ""


def _write_csv(p, gpu):
    import bench_fps as b
    row = {c: "" for c in b.COLUMNS}
    row.update(mode="m1", frames=10, fps=5, gpu=gpu, commit="0123456789abcdef-dirty", m2="off", source="v.mp4")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=b.COLUMNS)
        w.writeheader()
        w.writerow(row)


def test_render_md_provisional_and_unmeasured_t4(tmp_path):
    import bench_fps as b
    _write_csv(tmp_path / "a.csv", "Quadro T1000")
    b.render_md(tmp_path / "a.csv", tmp_path / "a.md")
    txt = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "TẠM" in txt
    assert "0123456789-dirty" in txt and "0123456789abcdef" not in txt
    t4 = [l for l in txt.splitlines() if "Kaggle T4" in l and "chưa đo" in l and l.startswith("|")]
    assert len(t4) == 1


def test_render_md_no_unmeasured_row_when_t4_present(tmp_path):
    import bench_fps as b
    _write_csv(tmp_path / "a.csv", "Tesla T4")
    b.render_md(tmp_path / "a.csv", tmp_path / "a.md")
    txt = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "TẠM" in txt
    assert not any("Kaggle T4" in l and l.startswith("|") for l in txt.splitlines())


# ---------- (5) safety_rules im lặng ----------
def test_safety_rules_import_prints_nothing():
    code = "import sys; sys.path.insert(0, %r); import rules.safety_rules" % str(ROOT / "src")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and r.stderr == ""
