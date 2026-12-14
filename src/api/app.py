"""REST + WebSocket API đọc sự kiện vi phạm từ SQLite, phục vụ ảnh minh chứng, video overlay đã ghi và dashboard tĩnh."""
import asyncio
from pathlib import Path
import os
import sys
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from .demo import router as demo_router
from storage.events import EventDB

LOG_DIR = Path(os.environ.get("SAFETY_LOG_DIR", "logs"))  # khớp --out-dir của stream.py
DB_PATH = str(LOG_DIR / "events.db")
STATIC_DIR = Path(__file__).resolve().parent / "static"
VIDEO_EXTS = {".mp4", ".webm", ".m4v", ".mov"}
WS_POLL_SEC = 0.5

app = FastAPI(title="SafetyMonitoring API")
app.include_router(demo_router)


def get_db():
    return EventDB(DB_PATH)


def public_event(e):
    """Thêm image_url (/evidence/<tên file>) kể cả khi image_path lưu đường dẫn kiểu Windows; giữ nguyên image_path."""
    out = dict(e)
    ip = e.get("image_path")
    name = ip.replace("\\", "/").rsplit("/", 1)[-1] if ip else ""
    out["image_url"] = f"/evidence/{name}" if name else None
    return out


def _safe_file(base, filename):
    """Chặn path traversal: chỉ nhận tên file thuần, không '..', không dấu phân cách."""
    safe = Path(filename).name
    if safe != filename or ".." in filename or "\\" in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = base / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return path


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/events")
def list_events(
    vtype: str | None = Query(default=None, description="Lọc theo loại vi phạm"),
    limit: int = Query(default=100, ge=1, le=1000),
    source: str | None = None,
    since: float | None = None,
    until: float | None = None,
    after_id: int | None = None,
):
    """since/until: timestamp epoch giây. after_id: chỉ trả id > after_id, sắp id TĂNG (để poll nối tiếp)."""
    db = get_db()
    try:
        evs = db.query(vtype=vtype, limit=limit, source=source, since=since, until=until, after_id=after_id)
        return {"count": db.count(), "events": [public_event(e) for e in evs]}
    finally:
        db.close()


@app.get("/events/count")
def count_events():
    db = get_db()
    try:
        return {"count": db.count()}
    finally:
        db.close()


@app.get("/stats")
def stats(source: str | None = None, since: float | None = None, until: float | None = None):
    db = get_db()
    try:
        return {"total": db.count(source=source, since=since, until=until),
                "by_type": db.stats(source=source, since=since, until=until),
                "sources": db.sources()}
    finally:
        db.close()


@app.get("/sources")
def list_sources():
    db = get_db()
    try:
        return {"sources": db.sources()}
    finally:
        db.close()


@app.get("/evidence/{filename}")
def get_evidence(filename: str):
    return FileResponse(str(_safe_file(LOG_DIR / "evidence", filename)))


@app.get("/videos")
def list_videos():
    d = LOG_DIR / "videos"
    names = sorted(p.name for p in d.iterdir() if p.suffix.lower() in VIDEO_EXTS) if d.is_dir() else []
    return {"videos": [{"name": n, "url": f"/videos/{n}"} for n in names]}


@app.get("/videos/{filename}")
def get_video(filename: str):
    """Video overlay do stream.py --save-video ghi vào <out-dir>/videos/."""
    path = _safe_file(LOG_DIR / "videos", filename)
    if path.suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="invalid file type")
    return FileResponse(str(path))


@app.get("/")
@app.get("/dashboard")
@app.get("/demo")
def dashboard():
    page = STATIC_DIR / "dashboard.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="dashboard.html missing")
    return FileResponse(str(page), media_type="text/html")


def _origin_ok(ws):
    """Chống cross-site WebSocket hijacking: Origin phải cùng host với yêu cầu hoặc nằm trong allowlist env
    WS_ALLOWED_ORIGINS (phân tách bằng dấu phẩy). Không có header Origin (client không phải trình duyệt) thì cho qua."""
    origin = ws.headers.get("origin")
    if not origin:
        return True
    allow = [o.strip().rstrip("/") for o in os.environ.get("WS_ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if origin.rstrip("/") in allow:
        return True
    from urllib.parse import urlparse
    return urlparse(origin).netloc == ws.headers.get("host", "")


@app.websocket("/ws/events")
async def ws_events(ws: WebSocket, after_id: int | None = None, vtype: str | None = None,
                    source: str | None = None):
    """Đẩy event mới (JSON từng event) bằng cách poll DB mỗi 0.5 s. Mặc định chỉ event SAU thời điểm kết nối;
    truyền ?after_id=N để nhận cả event có id > N đã có trước đó. Mỗi kết nối có connection DB riêng."""
    if not _origin_ok(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    db = get_db()
    try:
        last = after_id if after_id is not None else (db.max_id() or 0)
        while True:
            for e in db.query(vtype=vtype, source=source, limit=200, after_id=last):
                await ws.send_json(public_event(e))
                last = e["id"]
            try:  # vừa là nhịp poll 0.5 s, vừa phát hiện client ngắt kết nối
                msg = await asyncio.wait_for(ws.receive(), timeout=WS_POLL_SEC)
                if msg.get("type") == "websocket.disconnect":
                    break
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        db.close()
