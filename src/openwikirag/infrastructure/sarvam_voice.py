"""Sarvam adapters for short REST and realtime speech turns."""

import base64
import binascii
import json
import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlencode

import certifi
import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from openwikirag.application.voice import (
    MAX_REALTIME_FRAME_BYTES,
    RealtimeSpeechStream,
    VoiceInputError,
    VoiceOutputError,
    VoiceProviderError,
)


class SarvamRealtimeStream:
    def __init__(self, socket: ClientConnection) -> None:
        self._socket = socket

    async def send_audio(self, pcm: bytes) -> None:
        if not 0 < len(pcm) <= MAX_REALTIME_FRAME_BYTES or len(pcm) % 2:
            raise VoiceInputError("Expected at most 100 ms of mono 16 kHz PCM.")
        try:
            await self._socket.send(
                json.dumps({"event": "audio_input", "audio": base64.b64encode(pcm).decode("ascii")})
            )
        except (ConnectionClosed, OSError, TimeoutError) as exc:
            raise VoiceProviderError("Realtime speech recognition is unavailable.") from exc

    async def receive(self) -> dict[str, Any]:
        try:
            raw = await self._socket.recv()
            value = json.loads(raw)
        except (ConnectionClosed, OSError, TimeoutError) as exc:
            raise VoiceProviderError("Realtime speech recognition is unavailable.") from exc
        except (ValueError, TypeError) as exc:
            raise VoiceOutputError("Realtime speech recognition returned invalid data.") from exc
        if not isinstance(value, dict) or not isinstance(value.get("event"), str):
            raise VoiceOutputError("Realtime speech recognition returned invalid data.")
        if value["event"] == "error":
            raise VoiceProviderError("Realtime speech recognition is unavailable.")
        return value


class SarvamVoiceProvider:
    """Use one injected HTTP client for STT and TTS without logging audio or keys."""

    def __init__(self, client: httpx.AsyncClient, *, api_key: str) -> None:
        if not api_key.strip():
            raise ValueError("Sarvam API key is required.")
        self._client = client
        self._headers = {"api-subscription-key": api_key}

    @asynccontextmanager
    async def open_realtime_stt(self) -> AsyncIterator[RealtimeSpeechStream]:
        query = urlencode(
            {
                "model": "saaras:v4",
                "language_code": "auto",
                "mode": "translate",
                "stream_type": "fast",
                "endpointing": "vad",
                "encoding": "linear16",
                "sample_rate": 16000,
                "silence_duration_ms": 500,
                "min_speech_duration_ms": 250,
            }
        )
        try:
            async with connect(
                f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{query}",
                additional_headers={"Api-Subscription-Key": self._headers["api-subscription-key"]},
                open_timeout=5,
                close_timeout=2,
                max_size=8192,
                max_queue=4,
                proxy=None,
                ssl=ssl.create_default_context(cafile=certifi.where()),
            ) as socket:
                yield SarvamRealtimeStream(socket)
        except (ConnectionClosed, InvalidHandshake, OSError, TimeoutError) as exc:
            raise VoiceProviderError("Realtime speech recognition is unavailable.") from exc

    async def stream_speech(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip() or len(text) > 2500:
            raise VoiceOutputError("Answer text exceeds the speech output limit.")
        total = 0
        try:
            async with self._client.stream(
                "POST",
                "/text-to-speech/stream",
                headers=self._headers,
                json={
                    "text": text,
                    "language_code": "en-IN",
                    "model": "bulbul:v3",
                    "speaker": "shubh",
                    "output_audio_codec": "mp3",
                },
            ) as response:
                response.raise_for_status()
                if response.headers.get("content-type", "").split(";")[0] != "audio/mpeg":
                    raise VoiceOutputError("Speech synthesis returned invalid audio.")
                async for part in response.aiter_bytes(chunk_size=16384):
                    if not part:
                        continue
                    total += len(part)
                    if total > 8 * 1024 * 1024:
                        raise VoiceOutputError("Speech synthesis exceeded its audio limit.")
                    yield part
        except httpx.HTTPError as exc:
            raise VoiceProviderError("Speech synthesis is unavailable.") from exc
        if total == 0:
            raise VoiceOutputError("Speech synthesis returned no audio.")

    async def transcribe(self, wav: bytes) -> str:
        try:
            response = await self._client.post(
                "/speech-to-text",
                headers=self._headers,
                data={"model": "saaras:v4", "mode": "translate"},
                files={"file": ("question.wav", wav, "audio/wav")},
            )
            response.raise_for_status()
            value = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise VoiceProviderError("Speech recognition is unavailable.") from exc
        transcript = value.get("transcript") if isinstance(value, dict) else None
        if not isinstance(transcript, str) or not transcript.strip():
            raise VoiceOutputError("Speech recognition returned no words.")
        return transcript.strip()

    async def synthesize(self, text: str) -> bytes:
        if not text.strip() or len(text) > 2500:
            raise VoiceOutputError("Answer text exceeds the speech output limit.")
        try:
            response = await self._client.post(
                "/text-to-speech",
                headers=self._headers,
                json={
                    "text": text,
                    "language_code": "en-IN",
                    "model": "bulbul:v3",
                    "speaker": "shubh",
                    "output_audio_codec": "wav",
                },
            )
            response.raise_for_status()
            value = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise VoiceProviderError("Speech synthesis is unavailable.") from exc
        audios = value.get("audios") if isinstance(value, dict) else None
        if not isinstance(audios, list) or len(audios) != 1 or not isinstance(audios[0], str):
            raise VoiceOutputError("Speech synthesis returned no audio.")
        try:
            audio = base64.b64decode(audios[0], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise VoiceOutputError("Speech synthesis returned invalid audio.") from exc
        if len(audio) > 8 * 1024 * 1024 or not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE":
            raise VoiceOutputError("Speech synthesis returned invalid WAV audio.")
        return audio
