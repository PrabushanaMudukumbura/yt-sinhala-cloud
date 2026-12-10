"""FastAPI application entry point for YT Sinhala Live Translate."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from app.translator import LiveTranslationSession
from app.youtube import YouTubeExtractionError, extract_youtube_audio, parse_youtube_url

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("yt_sinhala_live")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="YT Sinhala Live Translate",
    description="Real-time YouTube to Sinhala speech-to-speech translator powered by Gemini Live API",
    version="1.0.0",
)


@app.get("/healthz", include_in_schema=False)
async def healthcheck() -> JSONResponse:
    """Health check endpoint for Render.com container probes."""
    return JSONResponse({"status": "ok", "service": "yt-sinhala-live-translate"})


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/manifest.json", include_in_schema=False)
async def pwa_manifest() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "manifest.json",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/sw.js", include_in_schema=False)
async def service_worker() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-cache",
            "Service-Worker-Allowed": "/",
        },
    )


@app.websocket("/ws/translate")
async def websocket_translate(websocket: WebSocket) -> None:
    """Bidirectional WebSocket endpoint controlling live YouTube -> Sinhala PCM streaming."""
    await websocket.accept()
    send_lock = asyncio.Lock()
    current_session: LiveTranslationSession | None = None
    extract_task: asyncio.Task[None] | None = None

    async def safe_send_json(payload: dict[str, object]) -> None:
        if websocket.client_state != WebSocketState.CONNECTED:
            return
        async with send_lock:
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_json(payload)

    async def safe_send_bytes(pcm_bytes: bytes) -> None:
        if websocket.client_state != WebSocketState.CONNECTED:
            return
        async with send_lock:
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_bytes(pcm_bytes)

    async def send_status(
        state: str, message: str, extra: dict[str, object] | None = None
    ) -> None:
        payload: dict[str, object] = {
            "type": "status",
            "state": state,
            "message": message,
        }
        if extra:
            payload.update(extra)
        try:
            await safe_send_json(payload)
        except Exception:
            logger.debug("Client disconnected before status update could be sent", exc_info=True)

    async def send_transcript(text: str) -> None:
        try:
            await safe_send_json({"type": "transcript", "text": text})
        except Exception:
            pass

    async def stop_active_work(notify: bool = False) -> None:
        nonlocal current_session, extract_task
        if extract_task is not None and not extract_task.done():
            extract_task.cancel()
            await asyncio.gather(extract_task, return_exceptions=True)
        extract_task = None

        if current_session is not None:
            session_to_stop = current_session
            current_session = None
            await session_to_stop.stop()

        if notify:
            await send_status("stopped", "Translation stopped.")

    async def launch_session(raw_url: str) -> None:
        nonlocal current_session
        try:
            parsed = parse_youtube_url(raw_url)
            await send_status(
                "extracting",
                "Extracting YouTube audio stream...",
                {"video_id": parsed.video_id, "start_seconds": parsed.start_seconds},
            )
            stream_info = await extract_youtube_audio(raw_url)
            session = LiveTranslationSession(
                stream_info=stream_info,
                on_audio_chunk=safe_send_bytes,
                on_status=send_status,
                on_transcript=send_transcript,
            )
            current_session = session
            session.start()
        except asyncio.CancelledError:
            raise
        except YouTubeExtractionError as exc:
            await send_status("error", str(exc))
        except Exception as exc:
            logger.exception("Failed to initialize translation session")
            await send_status("error", f"Could not start translation: {exc}")

    try:
        await send_status("ready", "Paste a YouTube link and tap Start Translation.")

        while True:
            raw_message = await websocket.receive_text()
            try:
                data = json.loads(raw_message)
            except json.JSONDecodeError:
                await send_status("error", "Invalid control message received.")
                continue

            action = str(data.get("action") or "").lower().strip()

            if action == "ping":
                await safe_send_json({"type": "pong"})
            elif action == "start":
                url = str(data.get("url") or "").strip()
                await stop_active_work(notify=False)
                extract_task = asyncio.create_task(launch_session(url))
            elif action == "stop":
                await stop_active_work(notify=True)
            else:
                await send_status("error", f"Unknown action: {action or '<empty>'}")

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception:
        logger.exception("Unexpected error in WebSocket connection loop")
    finally:
        await stop_active_work(notify=False)


# Mount static assets after explicit PWA root routes so /manifest.json and /sw.js get custom headers
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
