# OpenWikiRAG

[![CI](https://github.com/siddharthg2309/openwikirag/actions/workflows/ci.yml/badge.svg)](https://github.com/siddharthg2309/openwikirag/actions/workflows/ci.yml)

OpenWikiRAG turns stored documents into a structured Wiki, then uses that Wiki
to guide retrieval over the original sources and answer questions with
citations. Voice is planned as another way to ask and hear the same answer.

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

Rerun the local comparison with a PostgreSQL URL that can create and drop a
temporary schema and a running Qdrant service:

```bash
OPENWIKIRAG_TEST_POSTGRES_URL='<local PostgreSQL async URL>' \
OPENWIKIRAG_QDRANT_URL='http://127.0.0.1:6333' \
uv run python ops/benchmark_wiki_retrieval.py
```

The command uses and removes a uniquely named PostgreSQL schema and Qdrant
collection. The fixture and provider identity are included in its JSON report.

Voice is not implemented yet. The planned flow is:

```text
audio -> speech-to-text -> existing question path
answer -> citation validation -> text-to-speech -> audio
```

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
- Voice input and output are specified and unimplemented.
- Production capacity, broad retrieval quality, and hosted deployment remain
  unclaimed.

See [the engineering guide](docs/OPENWIKIRAG_ENGINEERING_GUIDE.md) for the
product flow and implementation boundaries.
