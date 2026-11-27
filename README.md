# OpenWikiRAG

[![CI](https://github.com/siddharthg2309/openwikirag/actions/workflows/ci.yml/badge.svg)](https://github.com/siddharthg2309/openwikirag/actions/workflows/ci.yml)

OpenWikiRAG turns stored documents into a structured Wiki, then uses that Wiki
to guide retrieval over the original sources and answer questions with
citations. Voice uses the same cited answer workflow for spoken questions.

## Product flow

```text
upload document
  -> store original and extract text
  -> create a structured Wiki page with source links
  -> index source chunks for lexical and semantic retrieval
  -> use Wiki lookup for broad questions
  -> retrieve and rank source evidence for detailed questions
  -> validate citations and return a grounded answer
```

The Wiki helps find relevant sections; the original document remains the
source of cited evidence. Broad questions can use Wiki pages to guide retrieval.
Detailed questions use hybrid search over source chunks. If the Wiki has no
useful match, retrieval falls back to the standard hybrid search path.

## Retrieval focus

The first paired local baseline used 10 authored documents, 8 labeled queries,
and 40 measured samples per retrieval path on PostgreSQL 16 and Qdrant 1.14.1.
Both paths reached source Recall@5 of 1.00 on this fixture. Wiki routing covered
4 of 6 overview-eligible queries. Wiki-routed p50/p95 latency was 7.01/9.03 ms;
workspace-wide retrieval was 4.65/6.59 ms. The run used the deterministic-hash
dense provider, so it does not measure semantic embedding quality. This small
fixture shows no latency improvement.

A second authored retrieval fixture exercises 20 documents, 50 indexed source
chunks, and 30 labeled questions. It reports document Recall@3 and exact
passage-evidence recall separately. With the deterministic-hash dense provider,
the new fixture measured sparse document/evidence recall of 0.80/0.80 and
hybrid recall of 0.37/0.30. These are development-regression results, not
semantic-model or production accuracy claims. Reproduce them with:

```bash
uv run python -m openwikirag.evaluation_cli \
  --dataset evals/retrieval_multichunk.json --k 3
```

On the same fixture, a pinned free local `nomic-embed-text:v1.5` model reached
90% document and evidence Recall@3 for dense retrieval. Sparse scored 80%,
hybrid scored 83.3%, and an optional pinned CPU cross-encoder reranking the
first 40 hybrid candidates scored 95%. The exact model identities, dataset
checksum, and per-question results are in
[`evals/retrieval-multichunk-nomic-2026-11-26.json`](evals/retrieval-multichunk-nomic-2026-11-26.json).
This is an authored in-memory quality comparison; Qdrant and production
latency were not measured in this run.

The same fixture was then indexed into a temporary 768-dimensional collection
on local Qdrant 1.14.1. Nomic and the 40-candidate cross-encoder produced:

| Search mode | Document Recall@3 | Evidence Recall@3 | MRR@3 | nDCG@3 | p50 / p95 local retrieval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 90% | 90% | 88.3% | 89.1% | 70.3 / 91.7 ms |
| Sparse | 80% | 80% | 78.3% | 78.8% | 6.3 / 8.2 ms |
| Hybrid | 80% | 80% | 80% | 80% | 63.7 / 82.2 ms |
| Hybrid + reranker | 95% | 95% | 96.7% | 96.4% | 197.1 / 239.2 ms |

Each timing has 30 samples after one warm-up per retrieval mode. It includes
query embedding, live Qdrant search, fusion, and reranking where applicable;
it excludes indexing and answer generation. The full [Qdrant result and
per-question scores](evals/retrieval-multichunk-qdrant-nomic-2026-11-26.json)
record the dataset checksum and model identities. Hybrid was 80% on Qdrant,
versus 83.3% in memory; the two paths ranked one labeled question differently.
These local authored-fixture timings and scores are not production claims.
The temporary collection was removed after the run; the application default
index still uses the original 128-dimensional configuration.

To reproduce with a running local Qdrant and Ollama and the optional `models`
dependency group installed:

```bash
uv run --extra models python ops/benchmark_qdrant_semantic.py \
  --digest 0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f \
  --reranker-revision 1b5cd67b15209f24824c50370e0397743aa9b787 \
  --output evals/retrieval-multichunk-qdrant-nomic-2026-11-26.json
```

Rerun the Wiki-route comparison with a PostgreSQL URL that can create and drop a
temporary schema and a running Qdrant service:

```bash
OPENWIKIRAG_TEST_POSTGRES_URL='<local PostgreSQL async URL>' \
OPENWIKIRAG_QDRANT_URL='http://127.0.0.1:6333' \
uv run python ops/benchmark_wiki_retrieval.py
```

The command uses and removes a uniquely named PostgreSQL schema and Qdrant
collection. The fixture and provider identity are included in its JSON report.

Short voice turns now use the same answer workflow as typed questions:

```text
authenticated WAV -> Sarvam STT -> existing answer run and citation validation
                  -> Sarvam TTS -> text, citations, and WAV audio
```

Set `SARVAM_API_KEY` in the server `.env` and configure the existing answer
model before calling `POST /api/v1/voice/answers` with multipart `audio`
(mono 16-bit PCM WAV, at most 30 seconds and 5 MiB) and optional
`conversation_id`. The response includes the transcript, owned answer-run ID,
validated answer/citations, base64 WAV audio, and STT/answer/TTS timings.
Raw audio is sent to Sarvam and is not retained in application storage;
multipart parsing may use a temporary upload buffer, which the route closes
after reading. The transcript becomes the normal persisted answer query. If TTS
fails after the answer completes, the response retains the answer and sets
`audio_status` to `unavailable`. Local fake-provider and full answer-path tests
pass. One isolated live walkthrough also completed upload, ingestion,
Sarvam STT, a citation-validated answer, and Sarvam TTS. Its single-run
STT/answer/TTS times were 707 ms / 34.7 s / 1.01 s. General speech quality
and production latency remain unverified.

For one realtime turn, connect to `WS /api/v1/voice/stream`. Send a JSON
`start` message with `access_token` and optional `conversation_id`, then mono
16-bit 16 kHz PCM binary frames of at most 100 ms each, followed by
`{"type":"end"}`. The route accepts at most 30 seconds of audio. It sends VAD
and partial/final transcript events, answer progress, the validated answer,
then MP3 audio chunks on the same socket. The API opens a separate Sarvam STT
socket; TTS uses Sarvam's HTTP audio stream. A single isolated local walkthrough
completed this path, including an owned source citation. Its first partial
arrived at 2.34 s and first audio at 27.36 s; answer generation accounted for
21.64 s of the 27.86 s total. These are one-run timings, not latency targets.

This host has `qwen2.5:7b` installed for answers. Set
`OPENWIKIRAG_ANSWER_MODEL=qwen2.5:7b` and
`OPENWIKIRAG_ANSWER_MODEL_DIGEST=845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`.
For the Compose API, use
`OPENWIKIRAG_ANSWER_BASE_URL=http://host.docker.internal:11434`; a host-run
API uses `http://127.0.0.1:11434`. Recheck the model digest on another machine.

## Current implementation

The repository contains a larger verified implementation, including tenant
isolation, transactional outbox delivery, Redis Streams, optional graph
retrieval, and durable conversation workflows. These are implementation depth
from earlier work; the current product focus is document storage, Wiki
generation, hybrid source retrieval, and cited answers.

The current local stack uses FastAPI, PostgreSQL, filesystem-backed object
storage, Redis Streams, a background worker, and Qdrant. Neo4j and MinIO are
optional. The current source code and its verification logs remain available
while future work follows the narrower product scope.

## Run locally

```bash
./ops/start_project.sh
```

The launcher starts the local dependencies, applies migrations, and waits for
the API and worker to become ready. Use `--all` to start optional Neo4j and
MinIO services.

## Project status

- Document upload, extraction, Wiki pages, hybrid retrieval, citation-grounded
  answers, and local service workflows are implemented and locally verified
  within the limits recorded in the project logs.
- A local paired retrieval baseline is available; its authored fixture does
  not establish broad semantic quality, and Wiki routing was slower in that
  measured environment.
- Short and one-turn realtime voice paths are locally verified with Sarvam;
  general speech quality and concurrent capacity remain unverified.
- Production capacity, broad retrieval quality, and hosted deployment remain
  unclaimed.

See [the engineering guide](docs/OPENWIKIRAG_ENGINEERING_GUIDE.md) for the
product flow and implementation boundaries.
