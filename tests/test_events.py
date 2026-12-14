import os, sys, tempfile
import sqlite3
import subprocess
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from storage.events import EventDB
from alerts.telegram import TelegramAlerter


def test_eventdb_insert_query(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    rid = db.insert(3, "no_helmet", 42, 0.91, "logs/evidence/x.jpg")
    assert rid >= 1
    assert db.count() == 1
    rows = db.query()
    assert rows[0]["track_id"] == 3
    assert rows[0]["violation_type"] == "no_helmet"
    assert rows[0]["frame_idx"] == 42
    assert rows[0]["image_path"] == "logs/evidence/x.jpg"
    only = db.query(vtype="zone")
    assert only == []
    db.close()


def test_eventdb_source_and_time(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    db.insert(1, "zone", 30, 0.8, None, source="clip_a.mp4", video_time_sec=1.0)
    db.insert(2, "zone", 60, 0.8)
    rows = db.query(source="clip_a.mp4")
    assert len(rows) == 1 and rows[0]["video_time_sec"] == 1.0 and rows[0]["source"] == "clip_a.mp4"
    assert db.query()[0]["source"] is None
    db.close()


def test_eventdb_migrates_old_schema(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, track_id INTEGER NOT NULL, "
                "violation_type TEXT NOT NULL, timestamp REAL NOT NULL, frame_idx INTEGER NOT NULL, "
                "confidence REAL, image_path TEXT)")
    con.execute("INSERT INTO events (track_id, violation_type, timestamp, frame_idx) VALUES (1, 'zone', 0, 5)")
    con.commit()
    con.close()
    db = EventDB(path)
    assert db.query()[0]["source"] is None
    db.insert(2, "no_helmet", 9, source="x", video_time_sec=0.3)
    assert db.count() == 2
    db.close()


def test_eventdb_query_matches_merged_types(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    db.insert(1, "no_vest+machinery", 1)
    db.insert(2, "no_vest", 2)
    db.insert(3, "no_helmet+no_vest", 3)
    db.insert(4, "zone", 4)
    db.insert(5, "xno_vest", 5)
    assert {r["track_id"] for r in db.query(vtype="no_vest")} == {1, 2, 3}
    assert {r["track_id"] for r in db.query(vtype="machinery")} == {1}
    db.close()


def test_telegram_mock(capsys):
    tg = TelegramAlerter(mock=True)
    assert tg.send("VIOLATION no_helmet track 1", "a.jpg") is True
    out = capsys.readouterr().out
    assert "[TELEGRAM MOCK]" in out
    assert "no_helmet" in out


def test_telegram_live_reports_http_error_without_token(monkeypatch, capsys):
    import requests
    import alerts.telegram as tgmod

    def bad_post(*a, **k):
        r = requests.Response()
        r.status_code = 401
        r.url = "https://api.telegram.org/botSECRET/sendMessage"
        return r

    monkeypatch.setattr(tgmod.requests, "post", bad_post)
    tg = TelegramAlerter(token="SECRET", chat_id="1", mock=False)
    assert tg.send("x") is True
    tg._pool.shutdown(wait=True)
    out = capsys.readouterr().out
    assert "[TELEGRAM FAIL] HTTPError" in out and "SECRET" not in out


def test_stream_rejects_incomplete_telegram_pair_before_opening_video(tmp_path, monkeypatch):
    import pytest
    from pipeline import stream

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["stream.py", "--detector", "best.pt", "--m3", "off", "--out-dir", str(out)])

    with pytest.raises(SystemExit) as exc:
        stream.main()

    assert exc.value.code == 2
    assert not out.exists()


def test_stream_telegram_uses_environment_only_for_real_processing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pipeline import stream

    created = []

    def alerter(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(send=lambda *_: None)

    monkeypatch.setattr(stream, "TelegramAlerter", alerter)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-123")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: object()))
    monkeypatch.setattr(stream.cv2, "VideoCapture", lambda _: SimpleNamespace(isOpened=lambda: False))
    argv = ["stream.py", "--detector", "best.pt", "--m3", "off", "--device", "cpu",
            "--out-dir", str(tmp_path), "--config", str(Path(__file__).resolve().parents[1] / "configs/safety.yaml")]

    monkeypatch.setattr(sys, "argv", argv)
    stream.main()
    assert created[-1] == {"token": "test-token", "chat_id": "-123", "mock": False}

    monkeypatch.setattr(sys, "argv", [*argv, "--mock"])
    stream.main()
    assert created[-1] == {"token": "", "chat_id": "", "mock": True}


# ---- tuần 8-10: stats, since/until, after_id, WAL, --reset-db
def _db_with_types(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    db.insert(1, "no_vest", 1, source="a")
    db.insert(2, "no_vest+machinery", 2, source="a")
    db.insert(3, "zone", 3, source="b")
    db.insert(4, "no_vest", 4, source="b")
    return db


def test_stats_splits_merged_types(tmp_path):
    db = _db_with_types(tmp_path)
    assert db.stats() == {"no_vest": 3, "machinery": 1, "zone": 1}
    assert db.stats(source="a") == {"no_vest": 2, "machinery": 1}
    assert db.stats(source="nope") == {}
    db.close()


def test_stats_empty_db(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    assert db.stats() == {} and db.sources() == []
    db.close()


def test_sources_distinct_sorted_no_null(tmp_path):
    db = _db_with_types(tmp_path)
    db.insert(9, "zone", 9)  # source None
    assert db.sources() == ["a", "b"]
    db.close()


def test_since_until_filter(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    db.insert(1, "zone", 1)
    time.sleep(0.05)
    t1 = time.time()
    time.sleep(0.05)
    db.insert(2, "zone", 2)
    time.sleep(0.05)
    t2 = time.time()
    time.sleep(0.05)
    db.insert(3, "zone", 3)
    assert {r["track_id"] for r in db.query(since=t1)} == {2, 3}
    assert {r["track_id"] for r in db.query(until=t2)} == {1, 2}
    assert {r["track_id"] for r in db.query(since=t1, until=t2)} == {2}
    assert db.query(since=time.time() + 100) == []
    assert db.stats(since=t1) == {"zone": 2}
    assert db.count(since=t1, until=t2) == 1
    db.close()


def test_after_id_only_greater_and_ascending(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    ids = [db.insert(i, "zone", i) for i in range(1, 9)]
    rows = db.query(after_id=ids[4])
    assert [r["id"] for r in rows] == ids[5:]
    assert db.query(after_id=ids[-1]) == []
    assert [r["id"] for r in db.query()] == sorted(ids, reverse=True)  # không after_id: mới nhất trước
    assert [r["id"] for r in db.query(after_id=0, limit=3)] == ids[:3]
    db.close()


def test_max_id(tmp_path):
    db = EventDB(str(tmp_path / "e.db"))
    assert db.max_id() is None
    i = db.insert(1, "zone", 1)
    assert db.max_id() == i
    db.close()


def test_wal_enabled_and_creates_side_files(tmp_path):
    p = tmp_path / "e.db"
    db = EventDB(str(p))
    db.insert(1, "zone", 1)
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    assert Path(str(p) + "-wal").exists()
    db.close()


def test_wal_old_db_still_readable(tmp_path):
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, track_id INTEGER NOT NULL, "
                "violation_type TEXT NOT NULL, timestamp REAL NOT NULL, frame_idx INTEGER NOT NULL, "
                "confidence REAL, image_path TEXT)")
    con.execute("INSERT INTO events (track_id, violation_type, timestamp, frame_idx) VALUES (1, 'zone', 5, 5)")
    con.commit()
    con.close()
    db = EventDB(path)
    assert db.count() == 1 and db.query()[0]["violation_type"] == "zone"
    db.close()


def test_concurrent_reader_while_writer_open(tmp_path):
    p = str(tmp_path / "e.db")
    w = EventDB(p)
    w.insert(1, "zone", 1)
    r = EventDB(p)
    w.insert(2, "zone", 2)
    assert r.count() == 2
    r.close()
    w.close()


def test_reset_db_removes_old_events_and_wal_shm(tmp_path):
    root = Path(__file__).parent.parent
    out = tmp_path / "logs"
    dbp = str(out / "events.db")
    db = EventDB(dbp)
    db.insert(77, "zone", 1, source="OLD")
    # giữ kết nối mở: -wal/-shm tồn tại thật cạnh DB
    assert Path(dbp + "-wal").exists() and Path(dbp + "-shm").exists()
    wal_before = Path(dbp + "-wal").stat().st_size
    assert wal_before > 0
    db.conn.close()  # đóng kết nối nhưng ta ép sót file phụ như khi process chết đột ngột
    Path(dbp + "-wal").write_bytes(b"junk-wal")
    Path(dbp + "-shm").write_bytes(b"junk-shm")
    r = subprocess.run([sys.executable, "-I", str(root / "src" / "pipeline" / "stream.py"), "--mock",
                        "--config", str(root / "configs" / "safety.yaml"), "--out-dir", str(out), "--reset-db"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(root))
    assert r.returncode == 0, r.stdout + r.stderr
    d2 = EventDB(dbp)
    evs = d2.query(limit=1000)
    assert evs and all(e["source"] == "mock" for e in evs)  # event cũ (OLD) đã bị xoá
    d2.close()
    for suf in ("-wal", "-shm"):
        f = Path(dbp + suf)
        assert not f.exists() or b"junk" not in f.read_bytes()
