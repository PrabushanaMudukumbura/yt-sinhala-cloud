"""Automated verification tests for YT Sinhala Live Translate."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import sys
import types as py_types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Provide lightweight stubs if optional packages are not installed in host Python outside Docker
if "yt_dlp" not in sys.modules:
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        yt_stub = py_types.ModuleType("yt_dlp")
        yt_utils = py_types.ModuleType("yt_dlp.utils")

        class _DownloadError(Exception):
            pass

        yt_utils.DownloadError = _DownloadError  # type: ignore[attr-defined]
        yt_stub.utils = yt_utils  # type: ignore[attr-defined]
        yt_stub.YoutubeDL = MagicMock()  # type: ignore[attr-defined]
        sys.modules["yt_dlp"] = yt_stub
        sys.modules["yt_dlp.utils"] = yt_utils

if "google.genai" not in sys.modules:
    try:
        from google import genai  # noqa: F401
    except ImportError:
        google_mod = sys.modules.setdefault("google", py_types.ModuleType("google"))
        genai_mod = py_types.ModuleType("google.genai")
        types_mod = py_types.ModuleType("google.genai.types")

        class _SimpleObj:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        types_mod.Blob = _SimpleObj  # type: ignore[attr-defined]
        types_mod.LiveConnectConfig = _SimpleObj  # type: ignore[attr-defined]
        types_mod.TranslationConfig = _SimpleObj  # type: ignore[attr-defined]
        types_mod.AudioTranscriptionConfig = _SimpleObj  # type: ignore[attr-defined]
        types_mod.Content = _SimpleObj  # type: ignore[attr-defined]

        class _Part(_SimpleObj):
            @classmethod
            def from_text(cls, text: str):
                return cls(text=text)

        types_mod.Part = _Part  # type: ignore[attr-defined]
        genai_mod.types = types_mod  # type: ignore[attr-defined]
        genai_mod.Client = MagicMock()  # type: ignore[attr-defined]
        google_mod.genai = genai_mod  # type: ignore[attr-defined]
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = types_mod

from app.translator import LiveTranslationSession, _decode_pcm_payload
from app.youtube import (
    AudioStreamInfo,
    FFmpegPCMStreamer,
    YouTubeExtractionError,
    align_pcm16_chunks,
    parse_youtube_url,
)


class YouTubeModuleTests(unittest.TestCase):
    def test_parse_youtube_url_variants(self) -> None:
        cases = [
            ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ", 0),
            ("https://m.youtube.com/watch?v=dQw4w9WgXcQ&t=1m30s", "dQw4w9WgXcQ", 90),
            ("https://youtu.be/jNQXAC9IVRw?si=abc123&t=45", "jNQXAC9IVRw", 45),
            ("https://www.youtube.com/shorts/abcdefghijk", "abcdefghijk", 0),
            ("https://www.youtube.com/live/1234567890_?start=12", "1234567890_", 12),
            ("youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ", 0),
        ]
        for raw, expected_id, expected_start in cases:
            parsed = parse_youtube_url(raw)
            self.assertEqual(parsed.video_id, expected_id)
            self.assertEqual(parsed.start_seconds, expected_start)
            self.assertEqual(
                parsed.canonical_url, f"https://www.youtube.com/watch?v={expected_id}"
            )

    def test_rejects_non_youtube_or_unsafe_urls(self) -> None:
        invalid_urls = [
            "",
            "file:///etc/passwd",
            "https://evil.example.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=short",
            "http://127.0.0.1:8000/watch?v=dQw4w9WgXcQ",
        ]
        for bad in invalid_urls:
            with self.assertRaises(YouTubeExtractionError):
                parse_youtube_url(bad)

    def test_pcm16_odd_byte_alignment(self) -> None:
        # Simulate an OS pipe splitting a 6-byte (3-sample) sequence as 3 bytes + 3 bytes
        aligned1, carry1 = align_pcm16_chunks(b"\x01\x02\x03", b"")
        self.assertEqual(aligned1, b"\x01\x02")
        self.assertEqual(carry1, b"\x03")

        aligned2, carry2 = align_pcm16_chunks(b"\x04\x05\x06", carry1)
        self.assertEqual(aligned2, b"\x03\x04\x05\x06")
        self.assertEqual(carry2, b"")

    def test_ffmpeg_command_flags(self) -> None:
        info = AudioStreamInfo(
            video_id="dQw4w9WgXcQ",
            title="Test Video",
            audio_url="https://rr1---sn.googlevideo.com/videoplayback?id=1",
            http_headers={"User-Agent": "Mozilla/5.0\r\nInjected: bad"},
            is_live=False,
            start_seconds=30,
        )
        streamer = FFmpegPCMStreamer(info)
        cmd = streamer.build_command()
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn("-re", cmd)
        self.assertIn("s16le", cmd)
        self.assertIn("pcm_s16le", cmd)
        self.assertIn("16000", cmd)
        self.assertIn("pipe:1", cmd)
        self.assertIn("-ss", cmd)
        headers_idx = cmd.index("-headers") + 1
        self.assertNotIn("\nInjected", cmd[headers_idx])


class TranslatorFallbackAndLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_to_gemini_4_live_and_clean_stop(self) -> None:
        info = AudioStreamInfo(
            video_id="dQw4w9WgXcQ",
            title="Sample Talk",
            audio_url="https://example.com/audio.m4a",
        )
        received_audio: list[bytes] = []
        statuses: list[tuple[str, str]] = []

        async def on_audio(chunk: bytes) -> None:
            received_audio.append(chunk)

        async def on_status(state: str, message: str, extra: dict | None = None) -> None:
            statuses.append((state, message))

        # Mock Gemini session yielding one 24kHz PCM chunk
        fake_session = MagicMock()
        fake_session.send_realtime_input = AsyncMock()

        async def fake_receive():
            part = MagicMock()
            part.inline_data.mime_type = "audio/pcm;rate=24000"
            part.inline_data.data = b"\x10\x00\x20\x00\x30\x00\x40\x00"
            msg = MagicMock()
            msg.server_content.model_turn.parts = [part]
            msg.server_content.output_transcription = None
            msg.data = None
            yield msg

        fake_session.receive = fake_receive

        connect_calls: list[str] = []

        class FakeConnectCtx:
            def __init__(self, model: str):
                self.model = model

            async def __aenter__(self):
                connect_calls.append(self.model)
                if self.model == "gemini-4-live-translate":
                    raise RuntimeError("Model unavailable on test key")
                return fake_session

            async def __aexit__(self, exc_type, exc, tb):
                return False

        fake_client = MagicMock()
        fake_client.aio.live.connect.side_effect = lambda model, config: FakeConnectCtx(model)

        async def fake_pcm_iter(stop_event=None):
            yield b"\x01\x00" * 1600

        with (
            patch("app.translator.create_genai_client", return_value=fake_client),
            patch.object(FFmpegPCMStreamer, "start", new=AsyncMock()),
            patch.object(FFmpegPCMStreamer, "stop", new=AsyncMock()) as mock_ffmpeg_stop,
            patch.object(FFmpegPCMStreamer, "iter_pcm_chunks", side_effect=fake_pcm_iter),
        ):
            session = LiveTranslationSession(
                stream_info=info,
                on_audio_chunk=on_audio,
                on_status=on_status,
            )
            task = session.start()
            await asyncio.wait_for(task, timeout=6.0)
            await session.stop()

            self.assertEqual(connect_calls, ["gemini-4-live-translate", "gemini-4-live"])
            self.assertEqual(received_audio, [b"\x10\x00\x20\x00\x30\x00\x40\x00"])
            self.assertTrue(any(st == "streaming" for st, _ in statuses))
            self.assertGreaterEqual(mock_ffmpeg_stop.await_count, 1)

    def test_decode_pcm_payload_even_alignment(self) -> None:
        self.assertEqual(_decode_pcm_payload(b"\x01\x02\x03"), b"\x01\x02")


class StaticPWAAndDeploymentTests(unittest.TestCase):
    def test_manifest_and_png_icons_valid(self) -> None:
        manifest_path = ROOT_DIR / "static" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "YT Sinhala Live Translate")
        self.assertEqual(manifest["display"], "standalone")

        for expected_size in (192, 512):
            icon_path = ROOT_DIR / "static" / "icons" / f"icon-{expected_size}.png"
            data = icon_path.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", data[16:24])
            self.assertEqual((width, height), (expected_size, expected_size))

    def test_frontend_requirements(self) -> None:
        html = (ROOT_DIR / "static" / "index.html").read_text(encoding="utf-8")
        js = (ROOT_DIR / "static" / "app.js").read_text(encoding="utf-8")

        self.assertIn('rel="manifest" href="/manifest.json"', html)
        self.assertIn("Start Translation", html)
        self.assertIn("Stop", html)
        self.assertNotIn("localhost", js.lower())
        self.assertIn("window.location.host", js)
        self.assertIn('"wss:" : "ws:"', js)
        self.assertIn('mute: "1"', js)
        self.assertIn("24000", js)

    def test_dockerfile_and_gitignore_requirements(self) -> None:
        dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
        gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
        reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")

        self.assertIn("FROM python:3.11-slim", dockerfile)
        self.assertIn("ffmpeg", dockerfile)
        self.assertIn("0.0.0.0", dockerfile)
        self.assertIn("${PORT:-8000}", dockerfile)
        self.assertIn(".env", gitignore)
        self.assertIn("__pycache__/", gitignore)
        self.assertIn("venv/", gitignore)
        self.assertIn("google-genai", reqs)
        self.assertIn("fastapi", reqs)
        self.assertIn("yt-dlp", reqs)


if __name__ == "__main__":
    unittest.main()
