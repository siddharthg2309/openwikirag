"""Authenticated short audio turn over the existing durable answer workflow."""

import base64
import time
from collections.abc import AsyncGenerator
from typing import Annotated, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from openwikirag.application.answer_runs import AnswerRunService
from openwikirag.application.answers import GroundedAnswer
from openwikirag.application.voice import (
    MAX_VOICE_BYTES,
    SpeechToText,
    TextToSpeech,
    VoiceInputError,
    VoiceOutputError,
    VoiceProviderError,
    validate_wav,
)
from openwikirag.application.workflow import AnswerRequest
from openwikirag.core.config import get_settings
from openwikirag.infrastructure.sarvam_voice import SarvamVoiceProvider
from openwikirag.security.authorization import Principal

from .answer_dependencies import get_answer_run_service
from .answer_routes import mapped
from .dependencies import get_current_principal

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])


class VoiceAnswerResponse(BaseModel):
    run_id: UUID
    transcript: str
    answer: GroundedAnswer
    audio_status: Literal["available", "unavailable"]
    audio_base64: str | None = None
    latency_ms: dict[str, float]
    answer_stage_ms: dict[str, float]


async def get_voice_provider() -> AsyncGenerator[SarvamVoiceProvider]:
    key = get_settings().sarvam_api_key
    if not key:
        raise HTTPException(503, "Voice is not configured.")
    async with httpx.AsyncClient(base_url="https://api.sarvam.ai", timeout=30.0) as client:
        yield SarvamVoiceProvider(client, api_key=key)


@router.post("/answers", response_model=VoiceAnswerResponse)
async def create_voice_answer(
    audio: Annotated[UploadFile, File()],
    service: Annotated[AnswerRunService, Depends(get_answer_run_service)],
    provider: Annotated[SarvamVoiceProvider, Depends(get_voice_provider)],
    principal: Annotated[Principal, Depends(get_current_principal)],
    response: Response,
    conversation_id: Annotated[UUID | None, Form()] = None,
) -> VoiceAnswerResponse:
    """Transcribe, execute the owned text answer run, then speak its validated answer."""

    _ = principal  # Keep route authentication explicit even with an overridden service.
    started = time.perf_counter()
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    if audio.content_type not in {"audio/wav", "audio/x-wav"}:
        raise HTTPException(415, "Only PCM WAV audio is supported.")
    try:
        data = await audio.read(MAX_VOICE_BYTES + 1)
    finally:
        await audio.close()
    try:
        validate_wav(data)
    except VoiceInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    stt: SpeechToText = provider
    tts: TextToSpeech = provider
    stt_started = time.perf_counter()
    try:
        transcript = await stt.transcribe(data)
    except VoiceOutputError as exc:
        raise HTTPException(422, "No speech was recognized.") from exc
    except VoiceProviderError as exc:
        raise HTTPException(503, "Speech recognition is unavailable.") from exc
    if len(transcript) > 4096:
        raise HTTPException(422, "Recognized question is too long.")
    stt_ms = (time.perf_counter() - stt_started) * 1000
    answer_started = time.perf_counter()
    try:
        created = await service.create(
            AnswerRequest(query=transcript, conversation_id=conversation_id)
        )
        completed = await service.execute(created.id)
    except Exception as exc:
        raise mapped(exc) from exc
    if completed.status != "complete" or completed.answer is None:
        raise HTTPException(503, "Answer generation is temporarily unavailable.")
    answer_ms = (time.perf_counter() - answer_started) * 1000
    tts_started = time.perf_counter()
    try:
        spoken = await tts.synthesize(completed.answer.text)
    except (VoiceProviderError, VoiceOutputError):
        return VoiceAnswerResponse(
            run_id=completed.id,
            transcript=transcript,
            answer=completed.answer,
            audio_status="unavailable",
            answer_stage_ms=dict(service.stage_latency_ms),
            latency_ms={
                "stt": stt_ms,
                "answer": answer_ms,
                "tts": (time.perf_counter() - tts_started) * 1000,
                "total": (time.perf_counter() - started) * 1000,
            },
        )
    return VoiceAnswerResponse(
        run_id=completed.id,
        transcript=transcript,
        answer=completed.answer,
        audio_status="available",
        audio_base64=base64.b64encode(spoken).decode("ascii"),
        answer_stage_ms=dict(service.stage_latency_ms),
        latency_ms={
            "stt": stt_ms,
            "answer": answer_ms,
            "tts": (time.perf_counter() - tts_started) * 1000,
            "total": (time.perf_counter() - started) * 1000,
        },
    )
