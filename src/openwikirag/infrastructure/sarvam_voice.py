"""Sarvam REST adapters for one short speech turn."""

import base64
import binascii

import httpx

from openwikirag.application.voice import VoiceOutputError, VoiceProviderError


class SarvamVoiceProvider:
    """Use one injected HTTP client for STT and TTS without logging audio or keys."""

    def __init__(self, client: httpx.AsyncClient, *, api_key: str) -> None:
        if not api_key.strip():
            raise ValueError("Sarvam API key is required.")
        self._client = client
        self._headers = {"api-subscription-key": api_key}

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
