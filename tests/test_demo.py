import json
import os
from contextlib import closing
from pathlib import Path
from uuid import UUID

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from src.api.app import app
from src.api import demo
from storage.events import EventDB


UPLOAD = b"\x00\x00\x00\x18ftypmp42"
HEADERS = {"Content-Type": "application/octet-stream"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pt"
    weights.touch()
    weights.with_name("scaler.npz").touch()
    monkeypatch.setattr(demo, "DEMO_DIR", tmp_path / "jobs")
    monkeypatch.setattr(demo, "model_paths", lambda: {"--m2-weights": weights})
    for key in demo.TELEGRAM_KEYS:
        monkeypatch.setenv(key, "configured-locally")
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


@pytest.mark.parametrize(("telegram", "drop", "confirm"), [(False, 0.12, 6), (True, 0, 8)])
def test_demo_runs_selected_profile_and_serves_isolated_results(client, monkeypatch, telegram, drop, confirm):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(ffmpeg, "get_ffmpeg_exe", lambda: "test-ffmpeg")

    def process(cmd, *, cwd, stdout, **kwargs):
        if cmd[0] == "test-ffmpeg":
            (cwd / cmd[-1]).write_bytes(b"video")
            return
        assert (cwd / cmd[cmd.index("--source") + 1]).read_bytes() == UPLOAD
        job_url = f"/demo/jobs/{UUID(cwd.name)}"
        stdout.write(b"frame 30: (360, 640, 3)\n")
        stdout.flush()
        progress = client.get(job_url).json()
        assert progress["state"] == "running" and progress["processed_frames"] == 30
        assert client.get(progress["original_url"]).content == UPLOAD
        cfg = yaml.safe_load(Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8"))
        assert cfg["m2"]["fall_motion_drop"] == drop
        assert cfg["temporal"]["fall_frames"] == confirm
        assert all((key in kwargs["env"]) == telegram for key in demo.TELEGRAM_KEYS)
        assert client.post("/demo/jobs?ext=mp4", content=UPLOAD, headers=HEADERS).status_code == 409
        (cwd / "run_meta.json").write_text(json.dumps({"frames": 65}), encoding="utf-8")
        (cwd / "overlay-raw.mp4").touch()
        image = cwd / "evidence" / "fall_1_000060.jpg"
        image.parent.mkdir()
        image.write_bytes(b"evidence")
        with closing(EventDB(str(cwd / "events.db"))) as db:
            db.insert(1, "fall", 60, image_path=str(image), video_time_sec=2.0)
        if telegram:
            stdout.write(b"[TELEGRAM FAIL] HTTPError\n")

    monkeypatch.setattr(demo.subprocess, "run", process)
    response = client.post(f"/demo/jobs?ext=mp4&telegram={telegram}", content=UPLOAD, headers=HEADERS)
    assert response.status_code == 202
    status_url = response.json()["status_url"]
    result = client.get(status_url).json()
    assert result["state"] == "complete"
    assert result["frames"] == 65 and result["event_count"] == 1
    assert result["processing_seconds"] >= 0
    assert result.get("telegram_failures") == (1 if telegram else None)
    saved = client.get("/demo/jobs").json()["jobs"]
    assert [entry["job_id"] for entry in saved] == [status_url.rsplit("/", 1)[-1]]
    assert client.get(result["video_url"]).content == b"video"
    original = client.get(result["original_url"], headers={"Range": "bytes=0-3"})
    assert original.status_code == 206 and original.content == UPLOAD[:4]
    assert client.get(result["events"][0]["image_url"]).content == b"evidence"
    assert client.get(status_url + "/evidence/events.db").status_code == 404
    folder = demo.DEMO_DIR / UUID(status_url.rsplit("/", 1)[-1]).hex
    assert (folder / "input.mp4").read_bytes() == UPLOAD
    assert not (folder / "overlay-raw.mp4").exists()
    preview = client.post(status_url + "/original-preview")
    assert preview.status_code == 200
    assert client.get(preview.json()["preview_url"]).content == b"video"


def test_demo_rejects_invalid_upload_and_releases_slot(client, monkeypatch):
    monkeypatch.setattr(demo, "MAX_BYTES", len(UPLOAD))
    assert client.post("/demo/jobs?ext=mp4", content=UPLOAD, headers={
        **HEADERS, "Origin": "http://other.test",
    }).status_code == 403
    assert client.post("/demo/jobs?ext=avi", content=UPLOAD, headers=HEADERS).status_code == 415
    assert client.post("/demo/jobs?ext=mp4", content=UPLOAD + b"0", headers=HEADERS).status_code == 413
    assert not demo.job_slot.locked()
    assert list(demo.DEMO_DIR.iterdir()) == []


def test_sample_catalog_only_lists_completed_jobs_with_both_videos(client):
    ready_id = UUID(int=1)
    missing_id = UUID(int=2)
    folder = demo.DEMO_DIR / ready_id.hex
    folder.mkdir(parents=True)
    catalog = [
        {"job_id": str(ready_id), "name": "Test 2", "description": "Fall and PPE"},
        {"job_id": str(missing_id), "name": "Unavailable", "description": "Missing files"},
    ]
    assert client.get("/demo/samples").json() == {"samples": []}
    (demo.DEMO_DIR / "samples.json").write_text(json.dumps(catalog), encoding="utf-8")
    (folder / "status.json").write_text('{"state": "complete"}', encoding="utf-8")
    (folder / "overlay.mp4").touch()
    assert client.get("/demo/samples").json() == {"samples": []}
    (folder / "input.mp4").touch()
    assert client.get("/demo/samples").json() == {
        "samples": [{"name": "Test 2", "description": "Fall and PPE", "status_url": f"/demo/jobs/{ready_id}"}]
    }


def test_history_lists_existing_playable_jobs_newest_first(client):
    assert client.get("/demo/jobs").json() == {"jobs": []}
    for folder_name, status, has_video, finished in [
        (UUID(int=1).hex, '{"state":"complete"}', True, 100),
        (UUID(int=2).hex, '{"state":"complete"}', True, 200),
        (UUID(int=3).hex, '{"state":"complete"}', False, 300),
        (UUID(int=4).hex, '{"state":"failed"}', True, 400),
        (UUID(int=5).hex, '{', True, 500),
        (UUID(int=6).hex, None, True, 600),
        ("other", '{"state":"complete"}', True, 700),
    ]:
        folder = demo.DEMO_DIR / folder_name
        folder.mkdir(parents=True)
        if has_video:
            (folder / "overlay.mp4").write_bytes(b"video")
        if status is not None:
            path = folder / "status.json"
            path.write_text(status, encoding="utf-8")
            os.utime(path, (finished, finished))

    jobs = client.get("/demo/jobs").json()["jobs"]
    assert [(entry["job_id"], entry["completed_at"]) for entry in jobs] == [
        (str(UUID(int=2)), 200), (str(UUID(int=1)), 100),
    ]
    assert client.get(f"/demo/jobs/{jobs[0]['job_id']}/video").content == b"video"
    assert client.get("/demo/jobs", headers={"Origin": "http://other.test"}).status_code == 403
