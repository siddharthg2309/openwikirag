"""Exercise one live document-to-cited-realtime-voice turn without printing secrets."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from websockets.asyncio.client import connect

SOURCE = (
    b"# Storage policy\n"
    b"OpenWikiRAG stores original document bytes in object storage.\n"
    b"The searchable Wiki is derived from the original document.\n"
)
QUESTION = "Where does OpenWikiRAG store original document bytes?"


class DemoError(Exception):
    """A live voice contract did not complete safely."""


def _key() -> str:
    key = os.getenv("SARVAM_API_KEY", "").strip()
    if not key:
        for line in Path(".env").read_text().splitlines():
            if line.startswith("SARVAM_API_KEY="):
                key = line.partition("=")[2].strip().strip('"').strip("'")
                break
    if not key:
        raise DemoError("Sarvam is not configured")
    return key


def _object(response: httpx.Response, label: str) -> dict[str, Any]:
    if response.status_code >= 400:
        raise DemoError(f"{label} returned HTTP {response.status_code}")
    value = response.json()
    if not isinstance(value, dict):
        raise DemoError(f"{label} returned an invalid object")
    return value


async def _question_audio(key: str) -> bytes:
    async with httpx.AsyncClient(base_url="https://api.sarvam.ai", timeout=30) as client:
        response = await client.post(
            "/text-to-speech",
            headers={"api-subscription-key": key},
            json={
                "text": QUESTION,
                "language_code": "en-IN",
                "model": "bulbul:v3",
                "speaker": "shubh",
                "output_audio_codec": "wav",
                "speech_sample_rate": 16000,
            },
        )
        payload = _object(response, "test-question synthesis")
    audios = payload.get("audios")
    if not isinstance(audios, list) or len(audios) != 1:
        raise DemoError("test-question synthesis returned no audio")
    wav_bytes = base64.b64decode(audios[0], validate=True)
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, 16000):
            raise DemoError("test-question audio format is incompatible")
        return reader.readframes(reader.getnframes())


async def _run(base_url: str, timeout_seconds: float) -> None:
    key = _key()
    pcm = await _question_audio(key)
    email = f"realtime-{uuid4().hex}@example.com"
    password = "OpenWikiRAG-realtime-demo-password"
    async with httpx.AsyncClient(base_url=base_url, timeout=15, trust_env=False) as client:
        registered = _object(
            await client.post(
                "/api/v1/auth/register",
                json={"tenant_name": "Realtime Voice Demo", "email": email, "password": password},
            ),
            "register",
        )
        tenant_id = UUID(registered["tenant_id"])
        token = _object(
            await client.post(
                "/api/v1/auth/token",
                json={
                    "grant_type": "password",
                    "email": email,
                    "password": password,
                    "tenant_id": str(tenant_id),
                },
            ),
            "token",
        )["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        uploaded = _object(
            await client.post(
                "/api/v1/documents",
                headers=headers,
                files={"upload": ("storage.md", SOURCE, "text/markdown")},
            ),
            "upload",
        )
        version_id = uploaded["document_version_id"]
        job_id = uploaded["ingestion_job_id"]
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            job = _object(await client.get(f"/api/v1/jobs/{job_id}", headers=headers), "job")
            if job.get("status") == "succeeded":
                break
            if job.get("status") == "dead_letter":
                raise DemoError("document ingestion failed")
            await asyncio.sleep(0.5)
        else:
            raise DemoError("document ingestion timed out")

    ws_url = base_url.replace("http://", "ws://", 1) + "/api/v1/voice/stream"
    started = time.perf_counter()
    event_types: list[str] = []
    first_partial_ms: float | None = None
    first_audio_ms: float | None = None
    audio_bytes = 0
    citation_count = 0
    done: dict[str, Any] | None = None
    async with connect(ws_url, proxy=None, max_size=1_048_576, open_timeout=10) as socket:
        await socket.send(json.dumps({"type": "start", "access_token": token}))
        ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
        if ready.get("type") != "ready":
            raise DemoError("realtime voice did not accept the owned session")

        async def send_audio() -> None:
            for offset in range(0, len(pcm), 3200):
                frame = pcm[offset : offset + 3200]
                if frame:
                    await socket.send(frame)
                await asyncio.sleep(0.1)
            await socket.send('{"type":"end"}')

        sender = asyncio.create_task(send_audio())
        try:
            async with asyncio.timeout(120):
                async for raw in socket:
                    if isinstance(raw, bytes):
                        audio_bytes += len(raw)
                        if first_audio_ms is None:
                            first_audio_ms = (time.perf_counter() - started) * 1000
                        continue
                    event = json.loads(raw)
                    kind = event.get("type")
                    event_types.append(kind)
                    if kind == "transcript_partial" and first_partial_ms is None:
                        first_partial_ms = (time.perf_counter() - started) * 1000
                    if kind == "error":
                        raise DemoError(f"realtime voice returned {event.get('code')}")
                    if kind == "answer":
                        answer = event.get("answer") or {}
                        citations = answer.get("citations") or []
                        if answer.get("status") != "answered" or not citations:
                            raise DemoError("answer was not citation-grounded")
                        if citations[0].get("document_version_id") != version_id:
                            raise DemoError("answer cited a different document version")
                        citation_count = len(citations)
                    if kind == "done":
                        done = event
                        break
            await sender
        finally:
            if not sender.done():
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
    if done is None or done.get("audio_status") != "available" or audio_bytes == 0:
        raise DemoError("realtime audio did not complete")
    if citation_count == 0 or "transcript_final" not in event_types:
        raise DemoError("realtime answer did not complete")
    print(
        json.dumps(
            {
                "status": "passed",
                "citation_count": citation_count,
                "audio_bytes": audio_bytes,
                "events": event_types,
                "first_partial_ms": round(first_partial_ms or 0, 1),
                "first_audio_ms": round(first_audio_ms or 0, 1),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "answer_stage_ms": {
                    name: round(value, 1)
                    for name, value in done.get("answer_stage_ms", {}).items()
                },
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one isolated realtime voice walkthrough.")
    parser.add_argument("--base-url", default="http://127.0.0.1:28180")
    parser.add_argument("--timeout-seconds", type=float, default=180)
    args = parser.parse_args()
    if not args.base_url.startswith("http://127.0.0.1:"):
        raise SystemExit("base URL must use a loopback Compose port")
    try:
        asyncio.run(_run(args.base_url.rstrip("/"), args.timeout_seconds))
    except (DemoError, httpx.HTTPError, TimeoutError, ValueError, OSError):
        print("realtime_voice_demo_failed", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
