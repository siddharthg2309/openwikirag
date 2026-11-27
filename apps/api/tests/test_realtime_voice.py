"""One-turn realtime voice protocol, ownership and provider failure contracts."""

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.app import realtime_voice_routes as routes
from openwikirag.application.voice import VoiceInputError, VoiceOutputError, VoiceProviderError
from openwikirag.infrastructure.sarvam_voice import SarvamRealtimeStream, SarvamVoiceProvider
from openwikirag.infrastructure.storage import ObjectStorage
from openwikirag.security.authorization import Principal, Role


class FakeSocket:
    def __init__(self, *messages: dict[str, Any]) -> None:
        self.incoming = list(messages)
        self.outgoing: list[dict[str, Any] | bytes] = []
        self.close_code: int | None = None

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict[str, Any]:
        await asyncio.sleep(0)
        if self.incoming:
            return self.incoming.pop(0)
        await asyncio.Future()
        raise AssertionError("unreachable")

    async def send_json(self, value: dict[str, Any]) -> None:
        self.outgoing.append(value)

    async def send_bytes(self, value: bytes) -> None:
        self.outgoing.append(value)

    async def close(self, *, code: int) -> None:
        self.close_code = code


class FakeStream:
    def __init__(self, *, final_text: str = "Where is the source?", fail: bool = False) -> None:
        self.events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.frames: list[bytes] = []
        self.final_text = final_text
        self.fail = fail
        self.silence_frames = 0

    async def send_audio(self, pcm: bytes) -> None:
        self.frames.append(pcm)
        if pcm.strip(b"\0") and len(self.frames) == 1:
            await self.events.put({"event": "vad.speech_start"})
            await self.events.put({"event": "transcript.partial", "text": "Where is"})
        if not pcm.strip(b"\0"):
            self.silence_frames += 1
            if self.silence_frames == 6:
                await self.events.put({"event": "vad.speech_end"})
                await self.events.put({"event": "transcript.final", "text": self.final_text})

    async def receive(self) -> dict[str, Any]:
        if self.fail:
            raise VoiceProviderError("provider failed")
        return await self.events.get()


class FakeProvider:
    def __init__(self, *, final_text: str = "Where is the source?") -> None:
        self.stream = FakeStream(final_text=final_text)
        self.opened = 0
        self.closed = 0
        self.tts_error = False

    @asynccontextmanager
    async def open_realtime_stt(self) -> AsyncIterator[FakeStream]:
        self.opened += 1
        try:
            yield self.stream
        finally:
            self.closed += 1

    async def stream_speech(self, text: str) -> AsyncIterator[bytes]:
        assert text == "Canonical source sentence. [1]"
        if self.tts_error:
            raise VoiceProviderError("tts failed")
        yield b"ID3first"
        yield b"second"


class FakeAnswerService:
    def __init__(self) -> None:
        self.run_id = uuid4()
        self.requests: list[Any] = []
        self.stage_latency_ms = {"retrieve": 1.0, "generate": 2.0}

    async def create(self, request: Any) -> Any:
        self.requests.append(request)
        return type("Created", (), {"id": self.run_id})()

    async def events(self, run_id: Any) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        assert run_id == self.run_id
        yield "progress", {"stage": "retrieve"}
        yield "progress", {"stage": "generate"}
        yield "answer", {
            "answer": {
                "status": "answered",
                "text": "Canonical source sentence. [1]",
                "citations": [{"quote": "Canonical source sentence."}],
            }
        }


def start(token: str = "test-token") -> dict[str, Any]:
    return {
        "type": "websocket.receive",
        "text": json.dumps({"type": "start", "access_token": token}),
    }


def audio_frame(size: int = 3200) -> dict[str, Any]:
    return {"type": "websocket.receive", "bytes": b"\x01\x00" * (size // 2)}


def end() -> dict[str, Any]:
    return {"type": "websocket.receive", "text": '{"type":"end"}'}


def event_types(socket: FakeSocket) -> list[str]:
    return [value["type"] for value in socket.outgoing if isinstance(value, dict)]


def setup(monkeypatch: pytest.MonkeyPatch) -> FakeAnswerService:
    service = FakeAnswerService()

    async def authorize(token: str, session: AsyncSession) -> Principal:
        assert token == "test-token"
        return Principal(str(uuid4()), str(uuid4()), Role.EDITOR)

    @asynccontextmanager
    async def answers(
        principal: Principal, session: AsyncSession, storage: ObjectStorage
    ) -> AsyncIterator[FakeAnswerService]:
        yield service

    monkeypatch.setattr(routes, "authenticate_token", authorize)
    monkeypatch.setattr(routes, "answer_service", answers)
    return service


async def call(socket: FakeSocket, provider: FakeProvider) -> None:
    await routes.realtime_voice(
        cast(Any, socket),
        cast(AsyncSession, object()),
        cast(ObjectStorage, object()),
        cast(Any, provider),
    )


async def test_realtime_turn_orders_partial_answer_and_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = setup(monkeypatch)
    provider = FakeProvider()
    socket = FakeSocket(start(), audio_frame(), end())
    await call(socket, provider)
    assert socket.close_code == 1000
    assert provider.opened == provider.closed == 1
    assert len(service.requests) == 1
    kinds = event_types(socket)
    assert kinds == [
        "ready",
        "vad.speech_start",
        "transcript_partial",
        "vad.speech_end",
        "transcript_final",
        "answer_progress",
        "answer_progress",
        "answer",
        "audio_start",
        "done",
    ]
    assert socket.outgoing[-3:-1] == [b"ID3first", b"second"]
    done_event = cast(dict[str, Any], socket.outgoing[-1])
    assert done_event["audio_status"] == "available"
    assert done_event["answer_stage_ms"] == {"retrieve": 1.0, "generate": 2.0}
    assert done_event["latency_ms"]["first_partial"] is not None
    assert done_event["latency_ms"]["first_audio"] is not None
    assert "test-token" not in str(socket.outgoing)


async def test_invalid_token_fails_before_provider_or_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = setup(monkeypatch)

    async def reject(token: str, session: AsyncSession) -> Principal:
        raise HTTPException(403, "foreign membership")

    monkeypatch.setattr(routes, "authenticate_token", reject)
    provider = FakeProvider()
    socket = FakeSocket(start("foreign-token"), audio_frame())
    await call(socket, provider)
    assert socket.close_code == 1008
    assert provider.opened == 0 and not service.requests
    assert event_types(socket) == ["error"]
    assert "foreign-token" not in str(socket.outgoing)


@pytest.mark.parametrize("messages", [(audio_frame(3202),), (end(),)])
async def test_realtime_input_is_bounded(
    monkeypatch: pytest.MonkeyPatch, messages: tuple[dict[str, Any], ...]
) -> None:
    service = setup(monkeypatch)
    provider = FakeProvider()
    socket = FakeSocket(start(), *messages)
    await call(socket, provider)
    assert socket.close_code == 1008
    assert provider.opened == provider.closed == 1
    assert not service.requests


async def test_empty_final_and_provider_failure_do_not_start_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = setup(monkeypatch)
    for provider in (FakeProvider(final_text=" "), FakeProvider()):
        if provider.stream.final_text.strip():
            provider.stream.fail = True
        socket = FakeSocket(start(), audio_frame(), end())
        await call(socket, provider)
        assert socket.close_code == 1011
        assert provider.closed == 1
    assert not service.requests


async def test_tts_failure_keeps_committed_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = setup(monkeypatch)
    provider = FakeProvider()
    provider.tts_error = True
    socket = FakeSocket(start(), audio_frame(), end())
    await call(socket, provider)
    assert socket.close_code == 1000
    assert len(service.requests) == 1
    assert event_types(socket)[-3:] == ["answer", "audio_unavailable", "done"]
    assert cast(dict[str, Any], socket.outgoing[-1])["audio_status"] == "unavailable"


async def test_client_disconnect_closes_provider_and_skips_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = setup(monkeypatch)
    provider = FakeProvider()
    socket = FakeSocket(start(), {"type": "websocket.disconnect", "code": 1000})
    await call(socket, provider)
    assert provider.opened == provider.closed == 1
    assert not service.requests


class FakeUpstreamSocket:
    def __init__(self, incoming: str) -> None:
        self.sent: list[str] = []
        self.incoming = incoming

    async def send(self, payload: str) -> None:
        self.sent.append(payload)

    async def recv(self) -> str:
        return self.incoming


async def test_sarvam_realtime_frames_and_streamed_tts_contract() -> None:
    upstream = FakeUpstreamSocket('{"event":"transcript.final","text":"Hello"}')
    stream = SarvamRealtimeStream(cast(Any, upstream))
    await stream.send_audio(b"\x01\x00" * 100)
    sent = json.loads(upstream.sent[0])
    assert sent["event"] == "audio_input"
    assert base64.b64decode(sent["audio"]) == b"\x01\x00" * 100
    assert (await stream.receive())["text"] == "Hello"
    with pytest.raises(VoiceInputError):
        await stream.send_audio(b"odd")
    upstream.incoming = '{"event":"error","code":"invalid_request","is_fatal":true}'
    with pytest.raises(VoiceProviderError):
        await stream.receive()

    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path != "/text-to-speech/stream":
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3audio")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://api.sarvam.ai"
    ) as client:
        provider = SarvamVoiceProvider(client, api_key="fake-key")
        assert b"".join([part async for part in provider.stream_speech("Hello")]) == b"ID3audio"
    assert seen[0].headers["api-subscription-key"] == "fake-key"
    body = json.loads(seen[0].content)
    assert body["model"] == "bulbul:v3" and body["output_audio_codec"] == "mp3"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-type": "application/json"})
        ),
        base_url="https://api.sarvam.ai",
    ) as client:
        with pytest.raises(VoiceOutputError):
            async for _ in SarvamVoiceProvider(client, api_key="fake-key").stream_speech("Hello"):
                pass
