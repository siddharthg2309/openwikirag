"""One bounded duplex voice turn over the existing cited answer workflow."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, MutableMapping
from contextlib import aclosing, asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from openwikirag.application.answer_runs import AnswerRunService
from openwikirag.application.voice import (
    MAX_REALTIME_FRAME_BYTES,
    MAX_REALTIME_PCM_BYTES,
    RealtimeSpeechStream,
    RealtimeVoiceProvider,
    VoiceInputError,
    VoiceOutputError,
    VoiceProviderError,
)
from openwikirag.application.workflow import AnswerRequest
from openwikirag.core.config import get_settings
from openwikirag.infrastructure.sarvam_voice import SarvamVoiceProvider
from openwikirag.infrastructure.storage import ObjectStorage
from openwikirag.security.authorization import Principal

from .answer_dependencies import get_answer_run_service
from .dependencies import authenticate_token, get_object_storage, get_session
from .search_dependencies import get_search_service

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])


class StartMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["start"]
    access_token: str = Field(min_length=1, max_length=4096)
    conversation_id: UUID | None = None


async def get_realtime_provider() -> AsyncGenerator[RealtimeVoiceProvider]:
    key = get_settings().sarvam_api_key
    if not key:
        raise HTTPException(503, "Voice is not configured.")
    async with httpx.AsyncClient(base_url="https://api.sarvam.ai", timeout=30.0) as client:
        yield SarvamVoiceProvider(client, api_key=key)


@asynccontextmanager
async def answer_service(
    principal: Principal, session: AsyncSession, storage: ObjectStorage
) -> AsyncIterator[AnswerRunService]:
    async with aclosing(get_search_service(principal, session, storage)) as search_generator:
        search = await anext(search_generator)
        async with aclosing(
            get_answer_run_service(principal, session, storage, search)
        ) as answer_generator:
            yield await anext(answer_generator)


async def _start(socket: WebSocket, session: AsyncSession) -> tuple[Principal, UUID | None]:
    message = await asyncio.wait_for(socket.receive(), timeout=5)
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    raw = message.get("text")
    if not isinstance(raw, str) or len(raw.encode()) > 8192:
        raise VoiceInputError("Invalid realtime start message.")
    try:
        start = StartMessage.model_validate_json(raw)
    except ValidationError as exc:
        raise VoiceInputError("Invalid realtime start message.") from exc
    principal = await authenticate_token(start.access_token, session)
    return principal, start.conversation_id


async def _transcribe(socket: WebSocket, stream: RealtimeSpeechStream) -> tuple[str, float | None]:
    """Forward at most one VAD-delimited utterance with bounded backpressure."""

    received_bytes = 0
    first_partial_ms: float | None = None
    started = time.perf_counter()
    client_task: asyncio.Task[MutableMapping[str, Any]] | None = asyncio.create_task(
        socket.receive()
    )
    provider_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(stream.receive())
    try:
        while time.perf_counter() - started < 45:
            pending: set[asyncio.Task[Any]] = {provider_task}
            if client_task is not None:
                pending.add(client_task)
            done, _ = await asyncio.wait(pending, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                raise VoiceProviderError("Realtime speech recognition timed out.")
            if provider_task in done:
                event = provider_task.result()
                kind = event.get("event")
                if kind in {"vad.speech_start", "vad.speech_end"}:
                    await socket.send_json({"type": kind})
                elif kind in {"transcript.partial", "transcript.final"}:
                    value = event.get("text")
                    if not isinstance(value, str) or len(value) > 4096:
                        raise VoiceOutputError("Realtime transcript is invalid.")
                    transcript = value.strip()
                    if kind == "transcript.final":
                        if not transcript:
                            raise VoiceOutputError("No speech was recognized.")
                        await socket.send_json({"type": "transcript_final", "text": transcript})
                        return transcript, first_partial_ms
                    if transcript:
                        if first_partial_ms is None:
                            first_partial_ms = (time.perf_counter() - started) * 1000
                        await socket.send_json({"type": "transcript_partial", "text": transcript})
                provider_task = asyncio.create_task(stream.receive())
            if client_task is not None and client_task in done:
                message = client_task.result()
                if message["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect(message.get("code", 1000))
                frame = message.get("bytes")
                if isinstance(frame, bytes):
                    if not 0 < len(frame) <= MAX_REALTIME_FRAME_BYTES or len(frame) % 2:
                        raise VoiceInputError("Invalid realtime PCM frame.")
                    received_bytes += len(frame)
                    if received_bytes > MAX_REALTIME_PCM_BYTES:
                        raise VoiceInputError("Realtime audio exceeds 30 seconds.")
                    await stream.send_audio(frame)
                    client_task = asyncio.create_task(socket.receive())
                else:
                    raw = message.get("text")
                    if not isinstance(raw, str) or len(raw) > 64:
                        raise VoiceInputError("Invalid realtime control message.")
                    try:
                        control = json.loads(raw)
                    except ValueError as exc:
                        raise VoiceInputError("Invalid realtime control message.") from exc
                    if control != {"type": "end"}:
                        raise VoiceInputError("Invalid realtime control message.")
                    if not received_bytes:
                        raise VoiceInputError("Realtime audio is empty.")
                    client_task = None
                    # Let server-side VAD see a bounded silence tail.
                    for _ in range(6):
                        await stream.send_audio(b"\0" * MAX_REALTIME_FRAME_BYTES)
        raise VoiceProviderError("Realtime speech recognition timed out.")
    finally:
        tasks = [provider_task, client_task]
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)


@router.websocket("/stream")
async def realtime_voice(
    socket: WebSocket,
    session: Annotated[AsyncSession, Depends(get_session)],
    storage: Annotated[ObjectStorage, Depends(get_object_storage)],
    provider: Annotated[RealtimeVoiceProvider, Depends(get_realtime_provider)],
) -> None:
    await socket.accept()
    started = time.perf_counter()
    try:
        principal, conversation_id = await _start(socket, session)
        await socket.send_json({"type": "ready", "encoding": "linear16", "sample_rate": 16000})
        stt_started = time.perf_counter()
        async with provider.open_realtime_stt() as stream:
            transcript, partial_ms = await _transcribe(socket, stream)
        stt_ms = (time.perf_counter() - stt_started) * 1000

        async with answer_service(principal, session, storage) as service:
            created = await service.create(
                AnswerRequest(query=transcript, conversation_id=conversation_id)
            )
            answer = None
            async for name, payload in service.events(created.id):
                if name == "progress":
                    await socket.send_json({"type": "answer_progress", "stage": payload["stage"]})
                elif name == "answer":
                    answer = payload.get("answer")
                    if not isinstance(answer, dict):
                        raise VoiceOutputError("Answer run produced no answer.")
                    await socket.send_json(
                        {"type": "answer", "run_id": str(created.id), "answer": answer}
                    )
            if answer is None:
                raise VoiceOutputError("Answer run produced no answer.")
            answer_stage_ms = dict(service.stage_latency_ms)

        first_audio_ms: float | None = None
        audio_status = "available"
        try:
            async for chunk in provider.stream_speech(str(answer["text"])):
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - started) * 1000
                    await socket.send_json({"type": "audio_start", "codec": "mp3"})
                await socket.send_bytes(chunk)
        except (VoiceProviderError, VoiceOutputError):
            audio_status = "unavailable"
            await socket.send_json({"type": "audio_unavailable"})
        await socket.send_json(
            {
                "type": "done",
                "run_id": str(created.id),
                "audio_status": audio_status,
                "answer_stage_ms": answer_stage_ms,
                "latency_ms": {
                    "stt_including_speech": stt_ms,
                    "first_partial": partial_ms,
                    "first_audio": first_audio_ms,
                    "total": (time.perf_counter() - started) * 1000,
                },
            }
        )
        await socket.close(code=1000)
    except (WebSocketDisconnect, OSError):
        return
    except (VoiceInputError, ValidationError, HTTPException) as exc:
        code = "unauthorized" if isinstance(exc, HTTPException) else "invalid_input"
        await socket.send_json({"type": "error", "code": code})
        await socket.close(code=1008)
    except Exception:
        await socket.send_json({"type": "error", "code": "unavailable"})
        await socket.close(code=1011)
