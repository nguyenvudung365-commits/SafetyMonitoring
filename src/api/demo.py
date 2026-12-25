"""Upload và chạy một video mỗi lượt cho dashboard demo trên localhost."""
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

import yaml
from anyio import open_file
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from storage.events import EventDB

ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(os.environ.get("SAFETY_LOG_DIR", "logs")).resolve() / "demo"
MAX_BYTES = 128 * 1024 * 1024
VIDEO_TYPES = {"mp4": "video/mp4", "mov": "video/quicktime", "m4v": "video/mp4",
               "webm": "video/webm", "avi": "video/x-msvideo"}
TELEGRAM_KEYS = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")
job_slot = Lock()
preview_slot = Lock()
active_job: UUID | None = None
logger = logging.getLogger(__name__)


def local_request(request: Request):
    hosts = {"127.0.0.1", "localhost", "::1"}
    origin = request.headers.get("origin")
    if (not request.client or request.client.host not in hosts or request.url.hostname not in hosts
            or (origin and origin != f"{request.url.scheme}://{request.url.netloc}")):
        raise HTTPException(403, "Demo chỉ chạy trên localhost.")


router = APIRouter(prefix="/demo", dependencies=[Depends(local_request)])


def model_paths():
    return {
        "--detector": ROOT / os.environ.get("SAFETY_M1_WEIGHTS", "results_m1/runs/detect/train-2/weights/best.pt"),
        "--m2-weights": ROOT / os.environ.get("SAFETY_M2_WEIGHTS", "weights/m2/best_tcn_m2.pt"),
        "--pose-model": ROOT / os.environ.get("SAFETY_POSE_WEIGHTS", "yolov8m-pose.pt"),
        "--m3-weights": ROOT / os.environ.get("SAFETY_M3_WEIGHTS", "yolo26n-reid.onnx"),
    }


def telegram_ready():
    return all(os.environ.get(key, "").strip() for key in TELEGRAM_KEYS)


@router.get("/settings")
def settings():
    return {"telegram_ready": telegram_ready()}


def matches_container(header: bytes, ext: str):
    if ext == "avi":
        return header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if ext == "webm":
        return header.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in header
    return header[4:8] == b"ftyp"


@router.post("/jobs", status_code=202)
async def start_job(request: Request, background_tasks: BackgroundTasks, ext: str, telegram: bool = False):
    global active_job
    if ext not in VIDEO_TYPES or request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Chọn video MP4, MOV, M4V, WebM hoặc AVI.")
    if telegram and not telegram_ready():
        raise HTTPException(409, "Máy chủ chưa cấu hình Telegram.")
    models = model_paths()
    if not all(path.is_file() for path in models.values()) or not models["--m2-weights"].with_name("scaler.npz").is_file():
        raise HTTPException(503, "Thiếu trọng số hoặc scaler. Xem phần Web demo trong README.")
    if not job_slot.acquire(blocking=False):
        raise HTTPException(409, "Đang xử lý một video khác. Vui lòng thử lại sau.")

    job_id = uuid4()
    folder = DEMO_DIR / job_id.hex
    source = folder / f"input.{ext}"
    upload = folder / "upload.tmp"
    created = False
    queued = False
    try:
        folder.mkdir(parents=True)
        created = True
        size = 0
        async with asyncio.timeout(120), await open_file(upload, "wb") as output:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Video vượt dung lượng tối đa 128 MB.")
                await output.write(chunk)
        with upload.open("rb") as uploaded:
            if not matches_container(uploaded.read(4096), ext):
                raise HTTPException(415, "Nội dung video không khớp định dạng đã chọn.")
        upload.replace(source)
        active_job = job_id
        background_tasks.add_task(run_job, source, models, telegram)
        queued = True
        return {"status_url": f"/demo/jobs/{job_id}", "state": "running"}
    except TimeoutError as exc:
        raise HTTPException(408, "Tải video lên quá lâu. Hãy thử video nhỏ hơn.") from exc
    finally:
        if not queued:
            active_job = None
            job_slot.release()
            if created:
                upload.unlink(missing_ok=True)
                source.unlink(missing_ok=True)
                folder.rmdir()


def run_job(source: Path, models: dict[str, Path], telegram: bool):
    global active_job
    started = time.monotonic()
    folder = source.parent
    intermediate = folder / "overlay-raw.mp4"
    profile = "v4" if telegram else "v5"
    status = {"profile": profile, "telegram": telegram}
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
        config = ROOT / "configs/safety.yaml"
        if not telegram:
            cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
            cfg["m2"]["fall_motion_drop"] = 0.12
            cfg["temporal"]["fall_frames"] = 6
            config = folder / "safety-v5.yaml"
            config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if not telegram:
            for key in TELEGRAM_KEYS:
                env.pop(key, None)
        command = [
            sys.executable, "-u", str(ROOT / "src/pipeline/stream.py"),
            "--source", source.name, "--config", str(config),
            "--out-dir", ".", "--save-video", intermediate.name,
            "--m2", "tcn", "--m3", "reid",
        ]
        for flag, path in models.items():
            command.extend((flag, str(path)))
        log_path = folder / "pipeline.log"
        with log_path.open("wb") as log:
            # Đường dẫn tương đối để OpenCV trên Windows xử lý được thư mục có dấu.
            subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1200)
            meta_path = folder / "run_meta.json"
            frames = json.loads(meta_path.read_text(encoding="utf-8"))["frames"] if meta_path.is_file() else 0
            if not frames:
                raise ValueError("Không đọc được khung hình đầu vào.")
            subprocess.run(
                [ffmpeg, "-nostdin", "-loglevel", "error", "-i", intermediate.name, "-an", "-c:v", "libx264",
                 "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "overlay.mp4"],
                cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        status.update(state="complete", frames=frames)
        if telegram:
            with log_path.open("rb") as log:
                status["telegram_failures"] = sum(line.startswith(b"[TELEGRAM FAIL]") for line in log)
    except subprocess.TimeoutExpired:
        status.update(state="failed", message="Xử lý quá thời gian. Hãy thử video ngắn hơn.")
    except Exception:
        logger.exception("Demo job %s failed; see pipeline.log", folder.name)
        status.update(state="failed", message="Không xử lý được video. Thử một video khác hoặc xem pipeline.log.")
    finally:
        try:
            intermediate.unlink(missing_ok=True)
            status["processing_seconds"] = round(time.monotonic() - started, 1)
            pending = folder / "status.tmp"
            pending.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
            pending.replace(folder / "status.json")
        finally:
            active_job = None
            job_slot.release()


def job_folder(job_id: UUID):
    folder = DEMO_DIR / job_id.hex
    if not folder.is_dir():
        raise HTTPException(404, "Không tìm thấy lượt phân tích.")
    return folder


def original_file(folder: Path):
    return next((file for file in folder.glob("input.*")
                 if file.suffix[1:] in VIDEO_TYPES and file.is_file()), None)


@router.get("/jobs")
def list_completed_jobs():
    try:
        folders = list(DEMO_DIR.iterdir())
    except FileNotFoundError:
        return {"jobs": []}
    jobs = []
    for folder in folders:
        if not re.fullmatch(r"[0-9a-f]{32}", folder.name) or not (folder / "overlay.mp4").is_file():
            continue
        path = folder / "status.json"
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
            completed_at = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if isinstance(status, dict) and status.get("state") == "complete":
            jobs.append({"job_id": str(UUID(folder.name)), "completed_at": completed_at})
    jobs.sort(key=lambda job: (job["completed_at"], job["job_id"]), reverse=True)
    return {"jobs": jobs}


@router.get("/samples")
def list_demo_samples():
    try:
        catalog = json.loads((DEMO_DIR / "samples.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"samples": []}
    samples = []
    for entry in catalog:
        job_id = UUID(entry["job_id"])
        folder = DEMO_DIR / job_id.hex
        status = folder / "status.json"
        if (original_file(folder) and (folder / "overlay.mp4").is_file() and status.is_file()
                and json.loads(status.read_text(encoding="utf-8"))["state"] == "complete"):
            samples.append({"name": entry["name"], "description": entry["description"],
                            "status_url": f"/demo/jobs/{job_id}"})
    return {"samples": samples}


def job_progress(folder: Path):
    try:
        with (folder / "pipeline.log").open("rb") as log:
            end = log.seek(0, os.SEEK_END)
            log.seek(max(0, end - 8192))
            tail = log.read(8192)
    except FileNotFoundError:
        return {}
    done = re.search(rb"(?m)^Done (\d+) frames", tail)
    if done:
        return {"processed_frames": int(done[1]), "preparing_result": True}
    frames = re.findall(rb"(?m)^frame (\d+):", tail)
    return {"processed_frames": int(frames[-1])} if frames else {}


@router.get("/jobs/{job_id}")
def job_status(job_id: UUID):
    folder = job_folder(job_id)
    base = f"/demo/jobs/{job_id}"
    original_url = f"{base}/original" if original_file(folder) else None
    path = folder / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if active_job == job_id or path.is_file():
            return {"state": "running", "original_url": original_url, **job_progress(folder)}
        status = {"state": "failed", "message": "Lượt phân tích bị gián đoạn. Hãy tải video lên lại."}
    status["original_url"] = original_url
    if status["state"] != "complete":
        return status
    with closing(EventDB(str(folder / "events.db"))) as db:
        events = db.query(limit=300, after_id=0)
        status["event_count"] = db.count()
    status["video_url"] = f"{base}/video"
    status["events"] = []
    for event in events:
        image = folder / "evidence" / Path(event["image_path"] or "").name
        status["events"].append({
            "type": event["violation_type"], "track_id": event["track_id"],
            "frame": event["frame_idx"], "time": event["video_time_sec"],
            "image_url": f"{base}/evidence/{image.name}" if image.is_file() else None,
        })
    return status


@router.get("/jobs/{job_id}/original")
def job_original(job_id: UUID, compatible: bool = False):
    folder = job_folder(job_id)
    source = folder / "original-preview.mp4" if compatible else original_file(folder)
    if source is None or not source.is_file():
        raise HTTPException(404, "Không tìm thấy video gốc của lượt này.")
    return FileResponse(source, media_type=VIDEO_TYPES[source.suffix[1:]],
                        headers={"X-Content-Type-Options": "nosniff"})


@router.post("/jobs/{job_id}/original-preview")
def make_original_preview(job_id: UUID):
    folder = job_folder(job_id)
    source = original_file(folder)
    if source is None:
        raise HTTPException(404, "Không tìm thấy video gốc của lượt này.")
    with preview_slot:
        preview = folder / "original-preview.mp4"
        if not preview.is_file():
            from imageio_ffmpeg import get_ffmpeg_exe

            temporary = folder / "original-preview.tmp.mp4"
            try:
                subprocess.run(
                    [get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-protocol_whitelist", "file",
                     "-i", source.name, "-map", "0:v:0", "-map", "0:a:0?",
                     "-vf", "scale=w='min(960,iw)':h='min(540,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                     "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-movflags", "+faststart", temporary.name],
                    cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120,
                )
                temporary.replace(preview)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                raise HTTPException(422, "Không tạo được bản xem tương thích cho video này.") from exc
            finally:
                temporary.unlink(missing_ok=True)
    return {"preview_url": f"/demo/jobs/{job_id}/original?compatible=true"}


@router.get("/jobs/{job_id}/video")
def job_video(job_id: UUID):
    folder = job_folder(job_id)
    overlay = folder / "overlay.mp4"
    status = folder / "status.json"
    if (not status.is_file() or json.loads(status.read_text(encoding="utf-8"))["state"] != "complete"
            or not overlay.is_file()):
        raise HTTPException(404, "Chưa có video kết quả.")
    return FileResponse(overlay, media_type="video/mp4")


@router.get("/jobs/{job_id}/evidence/{filename}")
def job_evidence(job_id: UUID, filename: str):
    folder = job_folder(job_id)
    if not re.fullmatch(r"[a-z0-9_-]+\.jpg", filename):
        raise HTTPException(404, "Không tìm thấy ảnh minh chứng.")
    image = folder / "evidence" / filename
    if not image.is_file():
        raise HTTPException(404, "Không tìm thấy ảnh minh chứng.")
    return FileResponse(image, media_type="image/jpeg")
