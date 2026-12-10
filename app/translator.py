"""Gemini Live API real-time Sinhala audio translation session manager."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
import logging
import os

from google import genai
from google.genai import types

from app.youtube import AudioStreamInfo, FFmpegPCMStreamer

logger = logging.getLogger(__name__)

PRIMARY_LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-4-live-translate").strip() or "gemini-4-live-translate"
FALLBACK_LIVE_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-4-live").strip() or "gemini-4-live"

SINHALA_TRANSLATOR_SYSTEM_INSTRUCTION = (
    "You are a strict real-time simultaneous speech-to-speech Sinhala (සිංහල) audio translator. "
    "Continuously listen to the incoming audio stream and immediately translate every spoken phrase "
    "into natural, clear, fluent conversational Sinhala speech.\n"
    "Strict rules:\n"
    "1. Output ONLY the translated Sinhala spoken audio.\n"
    "2. NEVER answer questions, NEVER converse with the speaker, and NEVER add introductions, "
    "explanations, disclaimers, or commentary.\n"
    "3. Match the original speaker's tone, emotion, urgency, and pacing.\n"
    "4. Translate continuously phrase-by-phrase with minimal latency.\n"
    "5. Ignore pure background music, applause, or silence. If a phrase is already spoken in Sinhala, "
    "repeat it faithfully in clear Sinhala."
)

AudioChunkCallback = Callable[[bytes], Awaitable[None]]
StatusCallback = Callable[[str, str, dict[str, object] | None], Awaitable[None]]
TranscriptCallback = Callable[[str], Awaitable[None]]


def create_genai_client() -> genai.Client:
    """Create a v1beta Google GenAI client reading GEMINI_API_KEY from the environment."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. Add it in your environment or Render dashboard."
        )
    return genai.Client(http_options={"api_version": "v1beta"})


def build_primary_translate_config() -> types.LiveConnectConfig | dict[str, object]:
    """Build LiveConnectConfig for `gemini-4-live-translate` targeting Sinhala (`si`)."""
    if hasattr(types, "TranslationConfig"):
        kwargs: dict[str, object] = {
            "response_modalities": ["AUDIO"],
            "translation_config": types.TranslationConfig(
                target_language_code="si",
                echo_target_language=True,
            ),
        }
        if hasattr(types, "AudioTranscriptionConfig"):
            kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()
        return types.LiveConnectConfig(**kwargs)

    # Dict fallback if running against an older minor version of google-genai
    return {
        "response_modalities": ["AUDIO"],
        "translation_config": {
            "target_language_code": "si",
            "echo_target_language": True,
        },
    }


def build_fallback_live_config() -> types.LiveConnectConfig:
    """Build LiveConnectConfig for `gemini-4-live` with strict Sinhala translator instructions."""
    kwargs: dict[str, object] = {
        "response_modalities": ["AUDIO"],
        "system_instruction": types.Content(
            parts=[types.Part.from_text(text=SINHALA_TRANSLATOR_SYSTEM_INSTRUCTION)]
        ),
    }
    if hasattr(types, "AudioTranscriptionConfig"):
        kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()
    return types.LiveConnectConfig(**kwargs)


def _decode_pcm_payload(payload: bytes | bytearray | str | None) -> bytes:
    """Normalize inline audio data from google-genai into raw 24kHz 16-bit PCM bytes."""
    if not payload:
        return b""
    if isinstance(payload, str):
        raw = base64.b64decode(payload)
    else:
        raw = bytes(payload)
    # Keep 16-bit sample alignment even
    if len(raw) % 2 == 1:
        raw = raw[:-1]
    return raw


class LiveTranslationSession:
    """Coordinates one YouTube -> ffmpeg -> Gemini Live -> WebSocket translation pipeline."""

    def __init__(
        self,
        stream_info: AudioStreamInfo,
        on_audio_chunk: AudioChunkCallback,
        on_status: StatusCallback,
        on_transcript: TranscriptCallback | None = None,
    ) -> None:
        self.stream_info = stream_info
        self._on_audio_chunk = on_audio_chunk
        self._on_status = on_status
        self._on_transcript = on_transcript
        self._stop_event = asyncio.Event()
        self._ffmpeg = FFmpegPCMStreamer(stream_info)
        self._runner_task: asyncio.Task[None] | None = None
        self._stop_lock = asyncio.Lock()
        self._last_rx_activity: float = 0.0

    @property
    def is_running(self) -> bool:
        return self._runner_task is not None and not self._runner_task.done()

    def start(self) -> asyncio.Task[None]:
        if self._runner_task is None:
            self._runner_task = asyncio.create_task(
                self._run(), name=f"translate-{self.stream_info.video_id}"
            )
        return self._runner_task

    async def stop(self) -> None:
        """Idempotently stop ffmpeg, cancel active streaming tasks, and close the Live session."""
        async with self._stop_lock:
            self._stop_event.set()
            await self._ffmpeg.stop()
            if self._runner_task is not None:
                if not self._runner_task.done() and self._runner_task is not asyncio.current_task():
                    self._runner_task.cancel()
                if self._runner_task is not asyncio.current_task():
                    await asyncio.gather(self._runner_task, return_exceptions=True)

    async def _connect_live_session(self, stack: AsyncExitStack, client: genai.Client):
        """Connect to `gemini-4-live-translate`, falling back to `gemini-4-live` if unavailable."""
        primary_config = build_primary_translate_config()
        try:
            session = await stack.enter_async_context(
                client.aio.live.connect(model=PRIMARY_LIVE_MODEL, config=primary_config)
            )
            return session, PRIMARY_LIVE_MODEL
        except asyncio.CancelledError:
            raise
        except Exception as primary_err:
            logger.warning(
                "Primary Live model '%s' connection failed (%s). Falling back to '%s'.",
                PRIMARY_LIVE_MODEL,
                primary_err,
                FALLBACK_LIVE_MODEL,
            )
            if PRIMARY_LIVE_MODEL == FALLBACK_LIVE_MODEL:
                raise
            await self._on_status(
                "connecting",
                f"Switching to fallback model ({FALLBACK_LIVE_MODEL})...",
                {"model": FALLBACK_LIVE_MODEL},
            )
            fallback_config = build_fallback_live_config()
            session = await stack.enter_async_context(
                client.aio.live.connect(model=FALLBACK_LIVE_MODEL, config=fallback_config)
            )
            return session, FALLBACK_LIVE_MODEL

    async def _stream_ffmpeg_to_gemini(self, session, stream_done: asyncio.Event) -> None:
        """Read 16kHz PCM chunks from ffmpeg and push them into Gemini Live API."""
        try:
            async for pcm_chunk in self._ffmpeg.iter_pcm_chunks(self._stop_event):
                if self._stop_event.is_set():
                    break
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=pcm_chunk,
                        mime_type="audio/pcm;rate=16000",
                    )
                )

            if not self._stop_event.is_set():
                # Signal end-of-audio stream so Gemini flushes its final translated phrase
                try:
                    await session.send_realtime_input(audio_stream_end=True)
                except TypeError:
                    pass
                except Exception:
                    logger.debug("Ignored audio_stream_end error on stream completion", exc_info=True)
        finally:
            stream_done.set()

    async def _stream_gemini_to_client(self, session, stream_done: asyncio.Event) -> None:
        """Continuously receive 24kHz Sinhala PCM chunks from Gemini across multiple turns."""
        while not self._stop_event.is_set():
            try:
                async for response in session.receive():
                    if self._stop_event.is_set():
                        return

                    emitted_audio_from_parts = False
                    server_content = getattr(response, "server_content", None)

                    if server_content is not None:
                        model_turn = getattr(server_content, "model_turn", None)
                        if model_turn and getattr(model_turn, "parts", None):
                            for part in model_turn.parts:
                                inline_data = getattr(part, "inline_data", None)
                                if inline_data and getattr(inline_data, "data", None):
                                    mime = (getattr(inline_data, "mime_type", "") or "").lower()
                                    if not mime or mime.startswith("audio/"):
                                        pcm_bytes = _decode_pcm_payload(inline_data.data)
                                        if pcm_bytes:
                                            self._last_rx_activity = asyncio.get_running_loop().time()
                                            emitted_audio_from_parts = True
                                            await self._on_audio_chunk(pcm_bytes)

                        output_tx = getattr(server_content, "output_transcription", None)
                        tx_text = getattr(output_tx, "text", None) if output_tx else None
                        if tx_text and self._on_transcript:
                            await self._on_transcript(tx_text)

                    if not emitted_audio_from_parts:
                        direct_data = getattr(response, "data", None)
                        if direct_data:
                            pcm_bytes = _decode_pcm_payload(direct_data)
                            if pcm_bytes:
                                self._last_rx_activity = asyncio.get_running_loop().time()
                                await self._on_audio_chunk(pcm_bytes)

                # `session.receive()` completes at each turn boundary; if ffmpeg finished, exit cleanly
                if stream_done.is_set():
                    break
            except asyncio.CancelledError:
                raise
            except Exception:
                if self._stop_event.is_set() or stream_done.is_set():
                    break
                raise

    async def _run(self) -> None:
        send_task: asyncio.Task[None] | None = None
        recv_task: asyncio.Task[None] | None = None
        stream_done = asyncio.Event()

        try:
            client = create_genai_client()
            await self._on_status(
                "connecting",
                "Connecting to Gemini Live Sinhala Translator...",
                {"video_id": self.stream_info.video_id, "title": self.stream_info.title},
            )

            async with AsyncExitStack() as stack:
                session, active_model = await self._connect_live_session(stack, client)
                await self._ffmpeg.start()

                await self._on_status(
                    "streaming",
                    f"Live Sinhala translation active ({active_model})",
                    {
                        "video_id": self.stream_info.video_id,
                        "title": self.stream_info.title,
                        "model": active_model,
                        "start_seconds": self.stream_info.start_seconds,
                        "sample_rate": 24000,
                    },
                )

                send_task = asyncio.create_task(
                    self._stream_ffmpeg_to_gemini(session, stream_done),
                    name=f"ffmpeg-to-gemini-{self.stream_info.video_id}",
                )
                recv_task = asyncio.create_task(
                    self._stream_gemini_to_client(session, stream_done),
                    name=f"gemini-to-ws-{self.stream_info.video_id}",
                )

                done, pending = await asyncio.wait(
                    {send_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                # Propagate any unexpected failure from whichever task completed first
                for finished in done:
                    if not finished.cancelled() and finished.exception() is not None:
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        raise finished.exception()  # type: ignore[misc]

                # If ffmpeg finished cleanly, allow Gemini to finish speaking its trailing phrase
                if send_task in done and recv_task in pending and not self._stop_event.is_set():
                    loop = asyncio.get_running_loop()
                    self._last_rx_activity = max(self._last_rx_activity, loop.time())
                    while not recv_task.done() and not self._stop_event.is_set():
                        await asyncio.sleep(0.35)
                        if loop.time() - self._last_rx_activity >= 4.0:
                            recv_task.cancel()
                            await asyncio.gather(recv_task, return_exceptions=True)
                            break
                elif recv_task in done and send_task in pending and not self._stop_event.is_set():
                    # Upstream Gemini session closed early while audio was still playing
                    send_task.cancel()
                    await asyncio.gather(send_task, return_exceptions=True)
                    raise RuntimeError("Gemini Live session closed unexpectedly.")

                if not self._stop_event.is_set():
                    await self._on_status(
                        "ended",
                        "Video stream finished.",
                        {"video_id": self.stream_info.video_id},
                    )
        except asyncio.CancelledError:
            logger.info("Translation session cancelled for video %s", self.stream_info.video_id)
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.exception("Translation pipeline error for %s", self.stream_info.video_id)
                await self._on_status("error", f"Translation error: {exc}", None)
        finally:
            self._stop_event.set()
            for task in (send_task, recv_task):
                if task is not None and not task.done():
                    task.cancel()
            active_tasks = [t for t in (send_task, recv_task) if t is not None]
            if active_tasks:
                await asyncio.gather(*active_tasks, return_exceptions=True)
            await self._ffmpeg.stop()
