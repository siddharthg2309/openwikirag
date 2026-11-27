"""Small provider-neutral voice boundary; audio never becomes answer evidence."""

import io
import wave
from typing import Protocol

MAX_VOICE_BYTES = 5 * 1024 * 1024
MAX_VOICE_SECONDS = 30


class VoiceInputError(ValueError):
    """The uploaded clip is unsafe or unsupported."""


class VoiceProviderError(Exception):
    """A speech provider could not complete the request."""


class VoiceOutputError(Exception):
    """A speech provider returned unusable output."""


def validate_wav(audio: bytes) -> None:
    """Accept only bounded mono 16-bit PCM WAV for synchronous transcription."""

    if not audio or len(audio) > MAX_VOICE_BYTES:
        raise VoiceInputError("Audio must be nonempty and at most 5 MiB.")
    try:
        with wave.open(io.BytesIO(audio), "rb") as reader:
            if (
                reader.getcomptype() != "NONE"
                or reader.getnchannels() != 1
                or reader.getsampwidth() != 2
                or not 8000 <= reader.getframerate() <= 48000
                or not 0 < reader.getnframes() <= reader.getframerate() * MAX_VOICE_SECONDS
            ):
                raise VoiceInputError("Expected mono 16-bit PCM WAV of at most 30 seconds.")
            if len(reader.readframes(reader.getnframes())) != reader.getnframes() * 2:
                raise VoiceInputError("Truncated WAV audio.")
    except (wave.Error, EOFError) as exc:
        raise VoiceInputError("Malformed WAV audio.") from exc


class SpeechToText(Protocol):
    async def transcribe(self, wav: bytes) -> str:
        """Return an English text query from a short audio clip."""


class TextToSpeech(Protocol):
    async def synthesize(self, text: str) -> bytes:
        """Return a complete WAV audio response."""
