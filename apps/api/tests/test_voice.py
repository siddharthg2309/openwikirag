"""Voice is an input/output adapter over the owner-scoped answer run."""

import base64
import io
import wave
from uuid import UUID, uuid4

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from apps.api.app.answer_dependencies import get_answer_run_service
from apps.api.app.dependencies import get_current_principal
from apps.api.app.main import app
from apps.api.app.voice_routes import get_voice_provider
from openwikirag.application.answer_runs import RunNotFoundError, RunView
from openwikirag.application.answers import GroundedAnswer
from openwikirag.application.voice import (
    VoiceInputError,
    VoiceOutputError,
    VoiceProviderError,
    validate_wav,
)
from openwikirag.application.workflow import AnswerRequest
from openwikirag.core.config import Settings
from openwikirag.infrastructure.sarvam_voice import SarvamVoiceProvider
from openwikirag.security.authorization import Principal, Role


def wav_clip(*, seconds: int = 1, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\0\0" * 16000 * seconds * channels)
    return buffer.getvalue()


def test_audio_rejects_empty_malformed_stereo_and_long_clips() -> None:
    validate_wav(wav_clip())
    for data in (
        b"",
        b"not audio",
        b"x" * (5 * 1024 * 1024 + 1),
        wav_clip()[:-10],
        wav_clip(channels=2),
        wav_clip(seconds=31),
    ):
        with pytest.raises(VoiceInputError):
            validate_wav(data)


def test_sarvam_key_uses_documented_environment_name_without_repr_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "test-secret")
    settings = Settings()
    assert settings.sarvam_api_key == "test-secret"
    assert "test-secret" not in repr(settings)


async def test_sarvam_adapter_contract_and_failure_paths() -> None:
    audio = wav_clip()
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/speech-to-text":
            return httpx.Response(200, json={"transcript": "Where is the source?"})
        return httpx.Response(200, json={"audios": [base64.b64encode(audio).decode()]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://api.sarvam.ai"
    ) as client:
        provider = SarvamVoiceProvider(client, api_key="test-key")
        assert await provider.transcribe(audio) == "Where is the source?"
        assert await provider.synthesize("Supported answer") == audio
    assert [request.url.path for request in seen] == ["/speech-to-text", "/text-to-speech"]
    assert all(request.headers["api-subscription-key"] == "test-key" for request in seen)
    assert b"saaras:v4" in seen[0].content and b"translate" in seen[0].content
    assert b'"model":"bulbul:v3"' in seen[1].content

    async def empty_stt(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"transcript": " "})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(empty_stt), base_url="https://api.sarvam.ai"
    ) as client:
        with pytest.raises(VoiceOutputError, match="no words"):
            await SarvamVoiceProvider(client, api_key="test-key").transcribe(audio)

    async def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(timeout), base_url="https://api.sarvam.ai"
    ) as client:
        provider = SarvamVoiceProvider(client, api_key="test-key")
        with pytest.raises(VoiceProviderError):
            await provider.transcribe(audio)
        with pytest.raises(VoiceProviderError):
            await provider.synthesize("Answer")

    async def empty_tts(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"audios": []})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(empty_tts), base_url="https://api.sarvam.ai"
    ) as client:
        with pytest.raises(VoiceOutputError, match="no audio"):
            await SarvamVoiceProvider(client, api_key="test-key").synthesize("Answer")


class FakeAnswerService:
    def __init__(self) -> None:
        self.request: AnswerRequest | None = None
        self.run_id = uuid4()
        self.executed = 0
        self.stage_latency_ms = {"retrieve": 3.0, "generate": 7.0}

    async def create(self, request: AnswerRequest) -> RunView:
        self.request = request
        if request.conversation_id == UUID(int=1):
            raise RunNotFoundError("Foreign conversation")
        return RunView(id=self.run_id, status="pending", attempts=0, error_code=None)

    async def execute(self, run_id: UUID) -> RunView:
        assert run_id == self.run_id
        self.executed += 1
        answer = GroundedAnswer(
            status="insufficient_evidence",
            text="Insufficient evidence in the available sources.",
            citations=(),
            provider_identity="fake-answer-v1",
            attempts=0,
            prompt_bytes=0,
        )
        return RunView(id=run_id, status="complete", attempts=1, error_code=None, answer=answer)


class FakeVoiceProvider:
    def __init__(self) -> None:
        self.stt_error: Exception | None = None
        self.tts_error: Exception | None = None
        self.calls: list[str] = []

    async def transcribe(self, wav: bytes) -> str:
        self.calls.append("stt")
        if self.stt_error:
            raise self.stt_error
        return "Where is the source?"

    async def synthesize(self, text: str) -> bytes:
        self.calls.append("tts")
        if self.tts_error:
            raise self.tts_error
        return wav_clip()


async def test_voice_route_reuses_answer_run_and_handles_negative_paths() -> None:
    service = FakeAnswerService()
    provider = FakeVoiceProvider()
    principal = Principal(subject_id=str(uuid4()), tenant_id=str(uuid4()), role=Role.VIEWER)
    app.dependency_overrides[get_answer_run_service] = lambda: service
    app.dependency_overrides[get_voice_provider] = lambda: provider
    app.dependency_overrides[get_current_principal] = lambda: principal
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", wav_clip(), "audio/wav")},
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["transcript"] == "Where is the source?"
            assert body["answer"]["status"] == "insufficient_evidence"
            assert body["audio_status"] == "available"
            assert set(body["latency_ms"]) == {"stt", "answer", "tts", "total"}
            assert body["answer_stage_ms"] == {"retrieve": 3.0, "generate": 7.0}
            assert body["latency_ms"]["total"] >= body["latency_ms"]["answer"]
            assert base64.b64decode(body["audio_base64"]) == wav_clip()
            assert response.headers["cache-control"] == "no-store"
            assert service.request is not None and service.request.query == body["transcript"]
            assert service.executed == 1 and provider.calls == ["stt", "tts"]

            provider.calls.clear()
            bad = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", b"bad", "audio/wav")},
            )
            assert bad.status_code == 422 and provider.calls == []
            unsupported = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.webm", b"audio", "audio/webm")},
            )
            assert unsupported.status_code == 415 and provider.calls == []
            foreign = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", wav_clip(), "audio/wav")},
                data={"conversation_id": str(UUID(int=1))},
            )
            assert foreign.status_code == 404 and service.executed == 1

            provider.stt_error = VoiceOutputError("empty")
            empty = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", wav_clip(), "audio/wav")},
            )
            assert empty.status_code == 422 and service.executed == 1
            provider.stt_error = VoiceProviderError("timeout")
            failed_stt = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", wav_clip(), "audio/wav")},
            )
            assert failed_stt.status_code == 503 and service.executed == 1
            provider.stt_error = None
            provider.tts_error = VoiceProviderError("timeout")
            failed_tts = await client.post(
                "/api/v1/voice/answers",
                files={"audio": ("question.wav", wav_clip(), "audio/wav")},
            )
            assert failed_tts.status_code == 200
            assert failed_tts.json()["audio_status"] == "unavailable"
            assert failed_tts.json()["audio_base64"] is None
            assert failed_tts.json()["answer"]["status"] == "insufficient_evidence"
            assert failed_tts.json()["answer_stage_ms"] == {
                "retrieve": 3.0,
                "generate": 7.0,
            }
            assert service.executed == 2
    finally:
        app.dependency_overrides.pop(get_answer_run_service, None)
        app.dependency_overrides.pop(get_voice_provider, None)
        app.dependency_overrides.pop(get_current_principal, None)


async def test_voice_route_requires_bearer_token() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/voice/answers",
            files={"audio": ("question.wav", wav_clip(), "audio/wav")},
        )
    assert response.status_code == 401
