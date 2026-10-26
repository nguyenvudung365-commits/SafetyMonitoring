import sys
import time
from pathlib import Path
import pytest
fastapi = pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from storage.events import EventDB
import api.app as appmod


def test_api_events(tmp_path, monkeypatch):
    db_path = str(tmp_path / "e.db")
    db = EventDB(db_path)
    db.insert(1, "no_helmet", 10, 0.9, "a.jpg")
    db.insert(2, "zone", 20, 0.8, "b.jpg")
    db.close()
    monkeypatch.setattr(appmod, "DB_PATH", db_path)
    assert appmod.health() == {"status": "ok"}
    r = appmod.list_events(vtype=None, limit=100)
    assert r["count"] == 2 and len(r["events"]) == 2
    r = appmod.list_events(vtype="zone", limit=100)
    assert len(r["events"]) == 1 and r["events"][0]["violation_type"] == "zone"
    assert appmod.count_events() == {"count": 2}
    with pytest.raises(Exception):
        appmod.get_evidence("missing.jpg")


# ---- tuần 8-10: HTTP-level (TestClient)
pytest.importorskip("httpx")
from fastapi.testclient import TestClient


@pytest.fixture
def env(tmp_path, monkeypatch):
    log = tmp_path / "logs"
    (log / "evidence").mkdir(parents=True)
    (log / "videos").mkdir()
    db_path = str(log / "events.db")
    monkeypatch.setattr(appmod, "DB_PATH", db_path)
    monkeypatch.setattr(appmod, "LOG_DIR", log)
    (log / "evidence" / "x.jpg").write_bytes(b"\xff\xd8jpg")
    (log / "videos" / "v.mp4").write_bytes(b"mp4data")
    (log / "videos" / "notes.txt").write_text("t")
    (tmp_path / "secret.txt").write_text("SECRET")
    (log / "secret2.txt").write_text("SECRET")
    return TestClient(appmod.app), db_path, log


def _seed(db_path):
    db = EventDB(db_path)
    db.insert(1, "no_vest", 10, 0.9, "x.jpg", source="a", video_time_sec=0.3)
    db.insert(2, "no_vest+machinery", 20, 0.8, "logs\\evidence\\x.jpg", source="a", video_time_sec=0.6)
    db.insert(3, "zone", 30, 0.7, "C:\\Users\\me\\logs\\evidence\\y.jpg", source="b", video_time_sec=1.0)
    db.close()


def test_http_stats(env):
    c, p, _ = env
    _seed(p)
    j = c.get("/stats").json()
    assert j["total"] == 3
    assert j["by_type"] == {"no_vest": 2, "machinery": 1, "zone": 1}
    assert j["sources"] == ["a", "b"]
    j = c.get("/stats", params={"source": "b"}).json()
    assert j["total"] == 1 and j["by_type"] == {"zone": 1}


def test_http_stats_empty(env):
    c, _, _ = env
    j = c.get("/stats").json()
    assert j["total"] == 0 and j["by_type"] == {} and j["sources"] == []


def test_http_sources(env):
    c, p, _ = env
    _seed(p)
    assert c.get("/sources").json() == {"sources": ["a", "b"]}


def test_http_events_after_id_and_filters(env):
    c, p, _ = env
    _seed(p)
    evs = c.get("/events", params={"after_id": 1}).json()["events"]
    assert [e["id"] for e in evs] == [2, 3]
    assert c.get("/events", params={"after_id": 3}).json()["events"] == []
    assert [e["id"] for e in c.get("/events").json()["events"]] == [3, 2, 1]
    assert [e["id"] for e in c.get("/events", params={"source": "a"}).json()["events"]] == [2, 1]
    assert [e["id"] for e in c.get("/events", params={"vtype": "machinery"}).json()["events"]] == [2]
    assert c.get("/events", params={"since": time.time() + 100}).json()["events"] == []
    assert len(c.get("/events", params={"until": time.time() + 100}).json()["events"]) == 3
    assert c.get("/events", params={"limit": 0}).status_code == 422


def test_http_events_image_url(env):
    c, p, _ = env
    _seed(p)
    evs = {e["id"]: e for e in c.get("/events").json()["events"]}
    assert evs[1]["image_url"] == "/evidence/x.jpg"
    assert evs[2]["image_url"] == "/evidence/x.jpg"  # image_path kiểu Windows
    assert evs[3]["image_url"] == "/evidence/y.jpg"
    assert evs[1]["image_path"] == "x.jpg"  # image_path giữ nguyên
    assert c.get(evs[1]["image_url"]).status_code == 200


def test_http_event_without_image_has_null_url(env):
    c, p, _ = env
    db = EventDB(p)
    db.insert(1, "zone", 1)
    db.close()
    assert c.get("/events").json()["events"][0]["image_url"] is None


def test_http_dashboard(env):
    c, _, _ = env
    for path in ("/dashboard", "/"):
        r = c.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert "<html" in r.text.lower()


def test_http_videos_list_and_get(env):
    c, _, _ = env
    assert c.get("/videos").json()["videos"] == [{"name": "v.mp4", "url": "/videos/v.mp4"}]
    r = c.get("/videos/v.mp4")
    assert r.status_code == 200 and r.content == b"mp4data"
    assert c.get("/videos/missing.mp4").status_code == 404
    assert c.get("/videos/notes.txt").status_code in (400, 404)


def test_http_videos_list_when_dir_missing(env):
    c, _, log = env
    import shutil
    shutil.rmtree(log / "videos")
    assert c.get("/videos").json() == {"videos": []}


@pytest.mark.parametrize("bad", ["..", "../x", "..\\x", "../../secret.txt", "/etc/passwd", "C:\\Windows\\win.ini",
                                 "a/b.mp4", "x\\y.mp4"])
def test_videos_traversal_blocked_direct(env, bad):
    with pytest.raises(Exception) as e:
        appmod.get_video(bad)
    assert getattr(e.value, "status_code", None) == 400
    with pytest.raises(Exception) as e:
        appmod.get_evidence(bad)
    assert getattr(e.value, "status_code", None) == 400


# Lưu ý: ".." và "../x" dạng thô bị httpx chuẩn hoá phía client thành "/" trước khi gửi (không tới được server),
# nên được kiểm ở test_videos_traversal_blocked_direct; ở mức HTTP dùng dạng mã hoá %2e%2e.
@pytest.mark.parametrize("bad", ["%2e%2e", "%2e%2e%2fsecret2.txt", "..%2fsecret2.txt",
                                 "%2fetc%2fpasswd", "C%3A%5CWindows%5Cwin.ini", "..%5Csecret2.txt",
                                 "%252e%252e", "/etc/passwd"])
def test_videos_traversal_blocked_http(env, bad):
    c, _, _ = env
    for base in ("/videos/", "/evidence/"):
        r = c.get(base + bad)
        assert r.status_code in (400, 404, 422), (base, bad, r.status_code)
        assert b"SECRET" not in r.content


def test_dotdot_returns_400(env):
    c, _, _ = env
    assert c.get("/videos/%2e%2e").status_code == 400
    assert c.get("/evidence/%2e%2e").status_code == 400


def test_ws_receives_new_event_only(env):
    c, p, _ = env
    _seed(p)
    with c.websocket_connect("/ws/events") as ws:
        db = EventDB(p)
        t0 = time.time()
        new_id = db.insert(9, "no_helmet", 99, 0.95, "z.jpg", source="a", video_time_sec=3.3)
        db.close()
        msg = ws.receive_json()
        assert time.time() - t0 <= 1.5
        assert msg["id"] == new_id == 4  # không gửi lại id 1..3
        assert msg["violation_type"] == "no_helmet" and msg["image_url"] == "/evidence/z.jpg"
        for k in ("id", "track_id", "violation_type", "timestamp", "frame_idx", "video_time_sec", "confidence",
                  "image_url", "source"):
            assert k in msg


def test_ws_after_id_replays_older(env):
    c, p, _ = env
    _seed(p)
    with c.websocket_connect("/ws/events?after_id=1") as ws:
        assert ws.receive_json()["id"] == 2
        assert ws.receive_json()["id"] == 3


def test_ws_filter_by_vtype(env):
    c, p, _ = env
    with c.websocket_connect("/ws/events?vtype=zone") as ws:
        db = EventDB(p)
        db.insert(1, "no_vest", 1)
        db.insert(2, "zone", 2)
        db.close()
        assert ws.receive_json()["violation_type"] == "zone"
