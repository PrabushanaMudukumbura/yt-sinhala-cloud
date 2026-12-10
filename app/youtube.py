"""YouTube URL validation, yt-dlp audio extraction, and ffmpeg 16kHz PCM streaming."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import os
import re
import tempfile
from typing import AsyncIterator
from urllib.parse import parse_qs, urlparse

import yt_dlp

logger = logging.getLogger(__name__)

# 16kHz * 2 bytes (16-bit signed little-endian) * 1 channel (mono) = 32,000 bytes/sec
INPUT_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
BYTES_PER_SECOND = INPUT_SAMPLE_RATE * BYTES_PER_SAMPLE
# 100ms chunks (3,200 bytes) recommended for low-latency Gemini Live audio streaming
PCM_CHUNK_BYTES = 3200
MAX_STREAM_LEAD_SECONDS = 0.40

_ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TIME_TOKEN_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$")


class YouTubeExtractionError(RuntimeError):
    """Raised when a YouTube URL is invalid or its audio stream cannot be extracted."""


@dataclass(slots=True)
class ParsedYouTubeURL:
    video_id: str
    canonical_url: str
    start_seconds: int = 0


@dataclass(slots=True)
class AudioStreamInfo:
    video_id: str
    title: str
    audio_url: str
    http_headers: dict[str, str] = field(default_factory=dict)
    is_live: bool = False
    duration: int | None = None
    start_seconds: int = 0


def _parse_timestamp_seconds(raw_value: str | None) -> int:
    """Convert YouTube timestamp query strings (e.g. '90', '1m30s', '1h2m3s') to seconds."""
    if not raw_value:
        return 0
    cleaned = raw_value.strip().lower()
    if cleaned.isdigit():
        return max(0, int(cleaned))
    match = _TIME_TOKEN_RE.match(cleaned)
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return max(0, hours * 3600 + minutes * 60 + seconds)


def parse_youtube_url(raw_url: str) -> ParsedYouTubeURL:
    """Validate a YouTube URL and extract its 11-char video ID and optional start offset."""
    if not raw_url or not isinstance(raw_url, str):
        raise YouTubeExtractionError("Please enter a YouTube URL.")

    candidate = raw_url.strip()
    if not candidate.startswith(("http://", "https://")):
        candidate = f"https://{candidate}"

    try:
        parsed = urlparse(candidate)
    except ValueError as exc:
        raise YouTubeExtractionError("Invalid URL format.") from exc

    if parsed.scheme not in ("http", "https"):
        raise YouTubeExtractionError("Only HTTP/HTTPS YouTube links are supported.")

    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_YOUTUBE_HOSTS:
        raise YouTubeExtractionError("Please provide a valid youtube.com or youtu.be URL.")

    query = parse_qs(parsed.query)
    path_parts = [part for part in parsed.path.split("/") if part]

    video_id: str | None = None
    if host in ("youtu.be", "www.youtu.be"):
        if path_parts:
            video_id = path_parts[0]
    elif "v" in query and query["v"]:
        video_id = query["v"][0]
    elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
        video_id = path_parts[1]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise YouTubeExtractionError("Could not find a valid 11-character YouTube video ID in that link.")

    raw_start = (query.get("t") or query.get("start") or [None])[0]
    start_seconds = _parse_timestamp_seconds(raw_start)

    return ParsedYouTubeURL(
        video_id=video_id,
        canonical_url=f"https://www.youtube.com/watch?v={video_id}",
        start_seconds=start_seconds,
    )


def _extract_stream_sync(parsed_url: ParsedYouTubeURL) -> AudioStreamInfo:
    """Blocking yt-dlp metadata/stream URL extraction (executed in a worker thread)."""
    temp_cookie_path: str | None = None
    try:
        ydl_opts: dict[str, object] = {
            "format": "bestaudio[protocol^=http][ext=m4a]/bestaudio[protocol^=http]/bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": 20,
            "nocheckcertificate": False,
        }

        cookies_file = os.environ.get("YT_COOKIES_FILE", "").strip()
        cookies_text = os.environ.get("YT_COOKIES", "").strip()
        if cookies_file and os.path.isfile(cookies_file):
            ydl_opts["cookiefile"] = cookies_file
        elif cookies_text:
            fd, temp_cookie_path = tempfile.mkstemp(prefix="yt_cookies_", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(cookies_text)
            ydl_opts["cookiefile"] = temp_cookie_path

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(parsed_url.canonical_url, download=False)

        if not info:
            raise YouTubeExtractionError("yt-dlp returned no stream metadata for this video.")

        audio_url = info.get("url")
        http_headers: dict[str, str] = dict(info.get("http_headers") or {})

        if not audio_url:
            formats = info.get("formats") or []
            audio_formats = [
                fmt
                for fmt in formats
                if fmt.get("url") and fmt.get("acodec") not in (None, "none")
            ]
            if not audio_formats:
                raise YouTubeExtractionError("No playable audio stream was found for this YouTube video.")
            chosen = audio_formats[-1]
            audio_url = chosen["url"]
            if chosen.get("http_headers"):
                http_headers.update(chosen["http_headers"])

        if not isinstance(audio_url, str) or not audio_url.startswith(("http://", "https://")):
            raise YouTubeExtractionError("Extracted stream URL has an unsupported protocol.")

        raw_duration = info.get("duration")
        duration = int(raw_duration) if isinstance(raw_duration, (int, float)) else None

        return AudioStreamInfo(
            video_id=parsed_url.video_id,
            title=str(info.get("title") or f"YouTube ({parsed_url.video_id})"),
            audio_url=audio_url,
            http_headers={str(k): str(v) for k, v in http_headers.items()},
            is_live=bool(info.get("is_live")),
            duration=duration,
            start_seconds=parsed_url.start_seconds,
        )
    except YouTubeExtractionError:
        raise
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc).strip()
        logger.warning("yt-dlp extraction failed for %s: %s", parsed_url.video_id, msg)
        raise YouTubeExtractionError(
            "Unable to extract audio from this YouTube video. Verify the video is public and playable."
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during yt-dlp extraction for %s", parsed_url.video_id)
        raise YouTubeExtractionError(f"Failed to resolve YouTube audio stream: {exc}") from exc
    finally:
        if temp_cookie_path and os.path.exists(temp_cookie_path):
            try:
                os.remove(temp_cookie_path)
            except OSError:
                pass


async def extract_youtube_audio(raw_url: str) -> AudioStreamInfo:
    """Validate `raw_url` and asynchronously extract its direct audio stream metadata."""
    parsed = parse_youtube_url(raw_url)
    return await asyncio.to_thread(_extract_stream_sync, parsed)


def _build_ffmpeg_headers(headers: dict[str, str]) -> str:
    """Format HTTP headers for ffmpeg's `-headers` CRLF option, filtering unsafe chars."""
    lines: list[str] = []
    for key, value in headers.items():
        clean_key = key.replace("\r", "").replace("\n", "").strip()
        clean_val = value.replace("\r", "").replace("\n", "").strip()
        if clean_key and clean_val:
            lines.append(f"{clean_key}: {clean_val}")
    return "\r\n".join(lines) + ("\r\n" if lines else "")


def align_pcm16_chunks(raw_chunk: bytes, carry: bytes) -> tuple[bytes, bytes]:
    """Ensure every emitted PCM16 little-endian chunk has an even byte length."""
    combined = carry + raw_chunk if carry else raw_chunk
    if len(combined) < BYTES_PER_SAMPLE:
        return b"", combined
    if len(combined) % BYTES_PER_SAMPLE == 1:
        return combined[:-1], combined[-1:]
    return combined, b""


class FFmpegPCMStreamer:
    """Manages an on-the-fly ffmpeg subprocess producing 16kHz 16-bit mono little-endian PCM."""

    def __init__(self, stream_info: AudioStreamInfo) -> None:
        self.stream_info = stream_info
        self._process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=15)
        self._closed = False

    def build_command(self) -> list[str]:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-re",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
        ]
        headers_blob = _build_ffmpeg_headers(self.stream_info.http_headers)
        if headers_blob:
            cmd.extend(["-headers", headers_blob])

        if self.stream_info.start_seconds > 0 and not self.stream_info.is_live:
            cmd.extend(["-ss", str(self.stream_info.start_seconds)])

        cmd.extend(
            [
                "-i",
                self.stream_info.audio_url,
                "-vn",
                "-sn",
                "-dn",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(INPUT_SAMPLE_RATE),
                "-ac",
                "1",
                "pipe:1",
            ]
        )
        return cmd

    async def start(self) -> None:
        """Spawn the ffmpeg subprocess and start draining stderr to prevent pipe deadlocks."""
        if self._process is not None:
            return
        cmd = self.build_command()
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg binary is not installed or not found on PATH.") from exc

        self._stderr_task = asyncio.create_task(self._drain_stderr(), name="ffmpeg-stderr-drain")

    async def _drain_stderr(self) -> None:
        if not self._process or not self._process.stderr:
            return
        try:
            while True:
                line = await self._process.stderr.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace").strip()
                if decoded:
                    self._stderr_lines.append(decoded)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("Ignored error draining ffmpeg stderr", exc_info=True)

    async def iter_pcm_chunks(
        self, stop_event: asyncio.Event | None = None
    ) -> AsyncIterator[bytes]:
        """Yield sample-aligned 16kHz 16-bit mono PCM chunks paced to real-time playback."""
        await self.start()
        assert self._process is not None and self._process.stdout is not None

        stdout = self._process.stdout
        loop = asyncio.get_running_loop()
        started_at: float | None = None
        total_bytes_emitted = 0
        carry = b""

        while not self._closed and (stop_event is None or not stop_event.is_set()):
            raw = await stdout.read(PCM_CHUNK_BYTES)
            if not raw:
                break

            aligned, carry = align_pcm16_chunks(raw, carry)
            if not aligned:
                continue

            if started_at is None:
                started_at = loop.time()

            total_bytes_emitted += len(aligned)
            audio_elapsed = total_bytes_emitted / BYTES_PER_SECOND
            wall_elapsed = loop.time() - started_at
            overshoot = audio_elapsed - (wall_elapsed + MAX_STREAM_LEAD_SECONDS)
            if overshoot > 0.005:
                await asyncio.sleep(overshoot)

            yield aligned

        # Check if ffmpeg exited unexpectedly before emitting any audio
        if total_bytes_emitted == 0 and not self._closed and (stop_event is None or not stop_event.is_set()):
            rc = await self._process.wait()
            if rc != 0:
                detail = "; ".join(self._stderr_lines) or f"exit code {rc}"
                raise RuntimeError(f"ffmpeg failed to read audio stream ({detail})")

    async def stop(self) -> None:
        """Terminate and reap the ffmpeg process cleanly without leaving zombie processes."""
        if self._closed:
            return
        self._closed = True

        proc = self._process
        self._process = None

        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.5)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    logger.warning("ffmpeg process did not exit promptly after SIGKILL")

        if self._stderr_task is not None:
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None
