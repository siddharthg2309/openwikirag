"""Compare Wiki-routed and workspace-wide retrieval against local services.

Run with:
    OPENWIKIRAG_TEST_POSTGRES_URL=postgresql+asyncpg://... \
    OPENWIKIRAG_QDRANT_URL=http://127.0.0.1:6333 \
    uv run python ops/benchmark_wiki_retrieval.py

The command creates a random PostgreSQL schema and Qdrant collection, loads only
the authored fixture, reports paired retrieval measurements, and removes those
temporary resources. It does not create answer-generation requests.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import AsyncQdrantClient
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from openwikirag.application.chunking import HierarchicalChunker
from openwikirag.application.deduplication import deduplicate_evidence
from openwikirag.application.embeddings import EmbeddingRequest
from openwikirag.application.extraction import MarkdownExtractor
from openwikirag.application.fusion import ReciprocalRankFusionService, RrfFusionConfig
from openwikirag.application.metadata import DeterministicMetadataExtractor
from openwikirag.application.query_routing import QueryRoutePlan, is_overview_query
from openwikirag.application.retrieval import (
    CandidateRetrievalConfig,
    CandidateRetrievalResult,
    CandidateRetrievalService,
    SearchRequest,
)
from openwikirag.application.search import SearchService
from openwikirag.application.sparse import (
    DeterministicHashSparseEmbeddingProvider,
    SparseEmbeddingConfig,
    SparseEmbeddingProvider,
    SparseEmbeddingRequest,
)
from openwikirag.application.vector_index import VectorCollectionConfig, VectorPointRequest
from openwikirag.core.config import Settings
from openwikirag.infrastructure.database import create_session_factory
from openwikirag.infrastructure.embedding_factory import (
    build_dense_embedding_config,
    build_dense_embedding_provider,
)
from openwikirag.infrastructure.models import (
    Base,
    Document,
    DocumentVersion,
    NormalizedDocumentArtifact,
    Tenant,
    WikiGenerationArtifact,
    WikiPageArtifact,
)
from openwikirag.infrastructure.qdrant import QdrantCollectionConfig, QdrantVectorIndex
from openwikirag.security.authorization import Principal, Role

DEFAULT_FIXTURE = Path(__file__).resolve().parents[1] / "evals" / "phase13_4_fixture.json"
MAX_FIXTURE_BYTES = 256 * 1024
MAX_FIXTURE_DOCUMENTS = 100
MAX_FIXTURE_QUERIES = 50
MAX_WARMUP = 100
MAX_ITERATIONS = 500
MAX_CANDIDATES = 100
MAX_TOP_K = 40


class BenchmarkConfigurationError(ValueError):
    """The local benchmark configuration is missing or outside its bounds."""


class BenchmarkCleanupError(RuntimeError):
    """A temporary benchmark schema or collection could not be removed."""


class BenchmarkFixtureDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    title: str = Field(min_length=1, max_length=512)
    wiki_summary: str = Field(min_length=1, max_length=2_000)
    source_text: str = Field(min_length=1, max_length=32_768)


class BenchmarkFixtureQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^q[0-9]{2}$")
    category: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    query: str = Field(min_length=1, max_length=4_096)
    wiki_eligible: bool
    relevant_documents: tuple[str, ...] = Field(min_length=1, max_length=10)


class BenchmarkFixture(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(pattern=r"^phase13\.4-fixture-v1$")
    description: str = Field(min_length=1, max_length=512)
    documents: tuple[BenchmarkFixtureDocument, ...] = Field(
        min_length=1, max_length=MAX_FIXTURE_DOCUMENTS
    )
    queries: tuple[BenchmarkFixtureQuery, ...] = Field(min_length=1, max_length=MAX_FIXTURE_QUERIES)

    @model_validator(mode="after")
    def validate_references(self) -> BenchmarkFixture:
        document_keys = tuple(document.key for document in self.documents)
        query_ids = tuple(query.id for query in self.queries)
        if len(document_keys) != len(set(document_keys)):
            raise ValueError("Fixture document keys must be unique.")
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Fixture query ids must be unique.")
        known_documents = set(document_keys)
        for query in self.queries:
            if not set(query.relevant_documents) <= known_documents:
                raise ValueError(f"Query {query.id} references an unknown fixture document.")
            if len(query.relevant_documents) != len(set(query.relevant_documents)):
                raise ValueError(f"Query {query.id} repeats a relevant document label.")
            if query.wiki_eligible and not is_overview_query(query.query):
                raise ValueError(
                    f"Query {query.id} is marked Wiki-eligible but is not an overview."
                )
        return self


@dataclass(frozen=True, slots=True)
class _IndexedDocument:
    spec: BenchmarkFixtureDocument
    document_id: UUID
    version_id: UUID
    source_checksum: str
    source_bytes: bytes
    metadata: Any
    chunks: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class _ArmResult:
    retrieval: CandidateRetrievalResult
    route: QueryRoutePlan
    elapsed_seconds: float


def _load_fixture(path: Path) -> BenchmarkFixture:
    if not path.is_file() or path.stat().st_size > MAX_FIXTURE_BYTES:
        raise BenchmarkConfigurationError("The benchmark fixture is missing or too large.")
    try:
        return BenchmarkFixture.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchmarkConfigurationError("The benchmark fixture is invalid.") from exc


def _bounded_positive_int(name: str, value: int, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise BenchmarkConfigurationError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _percentile(samples: tuple[float, ...], quantile: float) -> float:
    if not samples or not 0.0 <= quantile <= 1.0:
        raise BenchmarkConfigurationError("Percentiles need samples and a [0, 1] quantile.")
    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _latency_summary_ms(samples_seconds: tuple[float, ...]) -> dict[str, float | int | str]:
    if not samples_seconds or any(
        not math.isfinite(sample) or sample < 0 for sample in samples_seconds
    ):
        raise BenchmarkConfigurationError("Latency samples must be finite and non-negative.")
    milliseconds = tuple(sample * 1_000 for sample in samples_seconds)
    return {
        "unit": "milliseconds",
        "sample_count": len(milliseconds),
        "mean": statistics.fmean(milliseconds),
        "p50": _percentile(milliseconds, 0.50),
        "p95": _percentile(milliseconds, 0.95),
        "min": min(milliseconds),
        "max": max(milliseconds),
    }


def _paired_delta_summary_ms(samples_seconds: tuple[float, ...]) -> dict[str, float | int | str]:
    """Summarize baseline-minus-Wiki latency; positive values mean Wiki was faster."""

    if not samples_seconds or any(not math.isfinite(sample) for sample in samples_seconds):
        raise BenchmarkConfigurationError("Paired latency deltas must be finite.")
    milliseconds = tuple(sample * 1_000 for sample in samples_seconds)
    return {
        "unit": "milliseconds",
        "sample_count": len(milliseconds),
        "mean_workspace_minus_wiki": statistics.fmean(milliseconds),
        "p50_workspace_minus_wiki": _percentile(milliseconds, 0.50),
        "p95_workspace_minus_wiki": _percentile(milliseconds, 0.95),
    }


def _normalized_postgres_url(raw_url: str | None) -> URL:
    if not raw_url:
        raise BenchmarkConfigurationError(
            "Set OPENWIKIRAG_TEST_POSTGRES_URL to a local PostgreSQL database URL."
        )
    try:
        url = make_url(raw_url)
    except Exception as exc:
        raise BenchmarkConfigurationError("The PostgreSQL URL is invalid.") from exc
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+asyncpg")
    if url.drivername != "postgresql+asyncpg":
        raise BenchmarkConfigurationError("The benchmark requires PostgreSQL with asyncpg.")
    return url


def _safe_endpoint(raw_url: str, *, default_port: int) -> dict[str, str | int | None]:
    try:
        parsed = urlsplit(raw_url)
        return {
            "scheme": parsed.scheme,
            "host": parsed.hostname or "unknown",
            "port": parsed.port or default_port,
        }
    except ValueError:
        return {"scheme": "unknown", "host": "unknown", "port": None}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def _seed_postgres(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    documents: tuple[_IndexedDocument, ...],
) -> None:
    async with session_factory.begin() as session:
        tenant = Tenant(id=tenant_id, name="Phase 13.4 retrieval benchmark")
        session.add(tenant)
        await session.flush()
        for item in documents:
            key = item.spec.key
            document = Document(
                id=item.document_id,
                tenant_id=tenant_id,
                title=item.spec.title,
                source_type="markdown",
                current_version_id=None,
            )
            session.add(document)
            await session.flush()
            version = DocumentVersion(
                id=item.version_id,
                tenant_id=tenant_id,
                document_id=item.document_id,
                version_number=1,
                original_filename=f"{key}.md",
                sanitized_filename=f"{key}.md",
                source_type="markdown",
                media_type="text/markdown",
                byte_size=len(item.source_bytes),
                checksum_sha256=_sha256(item.source_bytes.decode("utf-8")),
                source_object_key=f"benchmark/{key}/source.md",
                status="ready",
                pipeline_version="phase13.4-fixture-v1",
            )
            session.add(version)
            await session.flush()
            document.current_version_id = item.version_id

            normalized_id = uuid5(NAMESPACE_URL, f"phase13.4-normalized:{key}")
            page_checksum = _sha256(f"{item.spec.title}\n{item.spec.wiki_summary}")
            generation_id = uuid5(NAMESPACE_URL, f"phase13.4-generation:{key}")
            result_checksum = _sha256(f"phase13.4-result:{key}:{page_checksum}")
            session.add(
                NormalizedDocumentArtifact(
                    id=normalized_id,
                    tenant_id=tenant_id,
                    document_version_id=item.version_id,
                    parser_name="markdown",
                    parser_version="phase13.4-fixture-v1",
                    content_checksum_sha256=item.source_checksum,
                    artifact_object_key=f"benchmark/{key}/normalized.json",
                    character_count=len(item.source_bytes.decode("utf-8")),
                    span_count=1,
                )
            )
            session.add(
                WikiGenerationArtifact(
                    id=generation_id,
                    tenant_id=tenant_id,
                    document_version_id=item.version_id,
                    normalized_artifact_id=normalized_id,
                    base_page_checksum=page_checksum,
                    source_artifact_checksum=item.source_checksum,
                    metadata_checksum=_sha256(f"phase13.4-metadata:{key}"),
                    prompt_checksum=_sha256("phase13.4-fixture-prompt"),
                    config_hash=_sha256("phase13.4-fixture-config"),
                    provider_identity="phase13.4-authored-fixture",
                    generation_version="phase13.4-fixture-v1",
                    result_checksum_sha256=result_checksum,
                    artifact_object_key=f"benchmark/{key}/generation.json",
                )
            )
            await session.flush()
            session.add(
                WikiPageArtifact(
                    id=uuid5(NAMESPACE_URL, f"phase13.4-page:{key}"),
                    tenant_id=tenant_id,
                    document_version_id=item.version_id,
                    normalized_artifact_id=normalized_id,
                    generation_artifact_id=generation_id,
                    page_checksum=page_checksum,
                    generation_result_checksum_sha256=result_checksum,
                    content_checksum_sha256=_sha256(f"phase13.4-content:{key}"),
                    page_title=item.spec.title,
                    page_search_text=f"{item.spec.title}. {item.spec.wiki_summary}",
                    page_summary_text=item.spec.wiki_summary,
                    artifact_object_key=f"benchmark/{key}/wiki-page.json",
                    review_status="approved",
                )
            )


async def _build_indexed_documents(
    fixture: BenchmarkFixture,
    *,
    tenant_id: UUID,
    dense_provider: Any,
    dense_config: Any,
    sparse_provider: DeterministicHashSparseEmbeddingProvider,
    sparse_config: SparseEmbeddingConfig,
    collection: VectorCollectionConfig,
    index: QdrantVectorIndex,
) -> tuple[_IndexedDocument, ...]:
    extractor = MarkdownExtractor()
    metadata_extractor = DeterministicMetadataExtractor()
    chunker = HierarchicalChunker()
    indexed: list[_IndexedDocument] = []
    for spec in fixture.documents:
        source_text = f"# {spec.title}\n\n{spec.source_text}\n"
        source_bytes = source_text.encode("utf-8")
        document = extractor.extract(source_bytes)
        metadata = metadata_extractor.extract(document=document)
        chunks = chunker.chunk(document).chunks
        document_id = uuid5(NAMESPACE_URL, f"phase13.4-document:{spec.key}")
        version_id = uuid5(NAMESPACE_URL, f"phase13.4-version:{spec.key}")
        for chunk in chunks:
            dense = await dense_provider.embed(
                EmbeddingRequest(
                    text=chunk.text,
                    input_checksum_sha256=chunk.content_checksum_sha256,
                    config=dense_config,
                )
            )
            sparse = await sparse_provider.embed(
                SparseEmbeddingRequest(
                    text=chunk.text,
                    input_checksum_sha256=chunk.content_checksum_sha256,
                    config=sparse_config,
                )
            )
            point = VectorPointRequest(
                tenant_id=tenant_id,
                document_id=document_id,
                document_version_id=version_id,
                chunk=chunk,
                metadata=metadata,
                pipeline_version="phase13.4-fixture-v1",
                collection=collection,
                dense=dense,
                sparse=sparse,
            ).build_point()
            await index.upsert(point)
        indexed.append(
            _IndexedDocument(
                spec=spec,
                document_id=document_id,
                version_id=version_id,
                source_checksum=document.checksum_sha256,
                source_bytes=source_bytes,
                metadata=metadata,
                chunks=chunks,
            )
        )
    return tuple(indexed)


async def _retrieve_arm(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    retrieval: CandidateRetrievalService,
    principal: Principal,
    request: SearchRequest,
    include_wiki: bool,
) -> tuple[CandidateRetrievalResult, QueryRoutePlan, float]:
    async with session_factory() as session:
        wiki_search = None
        if include_wiki:
            from openwikirag.application.wiki_search import WikiPageSearchService

            wiki_search = WikiPageSearchService(session)
        service = SearchService(
            retrieval=retrieval,
            resolver=cast(Any, None),
            wiki_search=wiki_search,
        )
        started = time.perf_counter()
        candidates, route = await service.retrieve_for_answer(
            principal=principal,
            request=request,
        )
        elapsed = time.perf_counter() - started
    return candidates, route, elapsed


def _ranked_source_keys(
    result: CandidateRetrievalResult,
    *,
    top_k: int,
    fusion: ReciprocalRankFusionService,
    key_by_version: dict[UUID, str],
) -> tuple[str, ...]:
    groups = deduplicate_evidence(fusion.fuse(result)).groups
    return tuple(
        key_by_version[group.representative.payload.document_version_id]
        for group in groups[:top_k]
        if group.representative.payload.document_version_id in key_by_version
    )


def _quality_metrics(
    outcomes: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    if not outcomes:
        raise BenchmarkConfigurationError("The benchmark has no labeled query outcomes.")

    def summarize(items: tuple[dict[str, Any], ...]) -> dict[str, float | int]:
        total_relevant = 0
        retrieved_relevant = 0
        hit_queries = 0
        for item in items:
            relevant = set(item["relevant_documents"])
            retrieved = set(item["ranked_documents"])
            total_relevant += len(relevant)
            retrieved_relevant += len(relevant & retrieved)
            hit_queries += bool(relevant & retrieved)
        return {
            "query_count": len(items),
            "source_recall_at_k": retrieved_relevant / total_relevant,
            "source_hit_rate_at_k": hit_queries / len(items),
        }

    by_category: dict[str, tuple[dict[str, Any], ...]] = {}
    for category in sorted({str(item["category"]) for item in outcomes}):
        by_category[category] = tuple(item for item in outcomes if item["category"] == category)
    return {
        "overall": summarize(outcomes),
        "by_category": {category: summarize(items) for category, items in by_category.items()},
    }


async def _run_benchmark(
    *,
    fixture: BenchmarkFixture,
    postgres_url: URL,
    qdrant_url: str,
    settings: Settings,
    warmup: int,
    iterations: int,
    candidate_limit: int,
    top_k: int,
) -> dict[str, Any]:
    tenant_id = uuid5(NAMESPACE_URL, "openwikirag:phase13.4:fixture-tenant")
    schema_name = f"owr_bench_{uuid4().hex}"
    collection_name = f"owr-p13-4-{uuid4().hex[:12]}"
    dense_config = build_dense_embedding_config(settings)
    dense_provider = build_dense_embedding_provider(settings)
    sparse_config = SparseEmbeddingConfig(index_space_size=2**20)
    sparse_provider = DeterministicHashSparseEmbeddingProvider()
    collection = VectorCollectionConfig(
        collection_name=collection_name,
        dense_dimensions=dense_config.dimensions,
        sparse_index_space_size=sparse_config.index_space_size,
    )
    retrieval_config = CandidateRetrievalConfig(
        dense=dense_config,
        sparse=sparse_config,
        collection=collection,
    )
    qdrant_client = AsyncQdrantClient(
        url=qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=15,
        check_compatibility=True,
    )
    qdrant_index = QdrantVectorIndex(
        qdrant_client,
        config=QdrantCollectionConfig(vector=collection),
    )
    admin_engine: AsyncEngine | None = None
    scoped_engine: AsyncEngine | None = None
    schema_created = False
    primary_error: BaseException | None = None
    cleanup_failures: list[str] = []
    report: dict[str, Any] | None = None

    try:
        admin_engine = create_async_engine(postgres_url, pool_pre_ping=True)
        async with admin_engine.begin() as connection:
            await connection.exec_driver_sql(f'CREATE SCHEMA "{schema_name}"')
        schema_created = True
        scoped_engine = admin_engine.execution_options(schema_translate_map={None: schema_name})
        async with scoped_engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        session_factory = create_session_factory(scoped_engine)

        await qdrant_index.ensure_schema()
        indexed_documents = await _build_indexed_documents(
            fixture,
            tenant_id=tenant_id,
            dense_provider=dense_provider,
            dense_config=dense_config,
            sparse_provider=sparse_provider,
            sparse_config=sparse_config,
            collection=collection,
            index=qdrant_index,
        )
        await _seed_postgres(
            session_factory,
            tenant_id=tenant_id,
            documents=indexed_documents,
        )

        retrieval = CandidateRetrievalService(
            qdrant_index,
            config=retrieval_config,
            dense_provider=dense_provider,
            sparse_provider=cast(SparseEmbeddingProvider, sparse_provider),
        )
        principal = Principal(
            subject_id="phase13.4-benchmark",
            tenant_id=str(tenant_id),
            role=Role.VIEWER,
        )
        versions = {item.spec.key: item.version_id for item in indexed_documents}
        key_by_version = {version: key for key, version in versions.items()}
        fusion = ReciprocalRankFusionService(RrfFusionConfig(fused_limit=candidate_limit))
        requests = tuple(
            (
                query,
                SearchRequest(
                    tenant_id=tenant_id,
                    query=query.query,
                    mode="hybrid",
                    candidate_limit=candidate_limit,
                ),
            )
            for query in fixture.queries
        )
        wiki_samples: list[float] = []
        workspace_samples: list[float] = []
        paired_deltas: list[float] = []
        route_counts: Counter[str] = Counter()
        route_reasons: Counter[str] = Counter()
        source_counts: dict[str, int] = {}
        first_outcomes: dict[str, dict[str, Any]] = {}
        outcome_routes: dict[str, dict[str, Any]] = {}
        total_cycles = warmup + iterations

        for cycle in range(total_cycles):
            for query_index, (query, request) in enumerate(requests):
                wiki_first = (cycle + query_index) % 2 == 0
                arms = (True, False) if wiki_first else (False, True)
                measured: dict[bool, tuple[CandidateRetrievalResult, QueryRoutePlan, float]] = {}
                for include_wiki in arms:
                    result, route, elapsed = await _retrieve_arm(
                        session_factory=session_factory,
                        retrieval=retrieval,
                        principal=principal,
                        request=request,
                        include_wiki=include_wiki,
                    )
                    measured[include_wiki] = (result, route, elapsed)
                if cycle < warmup:
                    continue

                wiki_result, wiki_route, wiki_elapsed = measured[True]
                workspace_result, workspace_route, workspace_elapsed = measured[False]
                wiki_samples.append(wiki_elapsed)
                workspace_samples.append(workspace_elapsed)
                paired_deltas.append(workspace_elapsed - wiki_elapsed)

                if query.id not in first_outcomes:
                    wiki_ranked = _ranked_source_keys(
                        wiki_result,
                        top_k=top_k,
                        fusion=fusion,
                        key_by_version=key_by_version,
                    )
                    workspace_ranked = _ranked_source_keys(
                        workspace_result,
                        top_k=top_k,
                        fusion=fusion,
                        key_by_version=key_by_version,
                    )
                    first_outcomes[query.id] = {
                        "query_id": query.id,
                        "category": query.category,
                        "relevant_documents": list(query.relevant_documents),
                        "ranked_documents": list(wiki_ranked),
                    }
                    source_counts[query.id] = len(wiki_result.dense_candidates) + len(
                        wiki_result.sparse_candidates
                    )
                    outcome_routes[query.id] = {
                        "wiki": {
                            "kind": wiki_route.kind,
                            "reason": wiki_route.reason,
                            "matched_versions": len(wiki_route.document_version_ids),
                            "candidate_count": source_counts[query.id],
                            "ranked_documents": list(wiki_ranked),
                        },
                        "workspace": {
                            "kind": workspace_route.kind,
                            "reason": workspace_route.reason,
                            "matched_versions": len(workspace_route.document_version_ids),
                            "candidate_count": (
                                len(workspace_result.dense_candidates)
                                + len(workspace_result.sparse_candidates)
                            ),
                            "ranked_documents": list(workspace_ranked),
                        },
                    }
                    route_counts[wiki_route.kind] += 1
                    route_reasons[wiki_route.reason] += 1

        if len(wiki_samples) != len(fixture.queries) * iterations:
            raise BenchmarkConfigurationError("The paired benchmark did not complete every sample.")

        wiki_outcomes = tuple(first_outcomes[query.id] for query in fixture.queries)
        workspace_outcomes = tuple(
            {
                "query_id": query.id,
                "category": query.category,
                "relevant_documents": list(query.relevant_documents),
                "ranked_documents": outcome_routes[query.id]["workspace"]["ranked_documents"],
            }
            for query in fixture.queries
        )
        eligible_count = sum(query.wiki_eligible for query in fixture.queries)
        wiki_route_count = sum(
            outcome_routes[query.id]["wiki"]["kind"] == "wiki_first"
            for query in fixture.queries
            if query.wiki_eligible
        )
        report = {
            "schema_version": "wiki-rag-paired-benchmark-v1",
            "scope": "authored local development fixture; retrieval candidates only",
            "workspace_wide_baseline": (
                "Same SearchService entry point with Wiki lookup omitted intentionally."
            ),
            "workload": {
                "documents": len(indexed_documents),
                "queries": len(fixture.queries),
                "warmup_iterations_per_query_and_arm": warmup,
                "measured_iterations_per_query_and_arm": iterations,
                "samples_per_arm": len(wiki_samples),
                "candidate_limit_per_dense_and_sparse_leg": candidate_limit,
                "final_source_top_k": top_k,
                "pair_order": "alternated by query and iteration",
            },
            "environment": {
                "postgres": _safe_endpoint(str(postgres_url), default_port=5432),
                "qdrant": _safe_endpoint(qdrant_url, default_port=6333),
                "temporary_postgres_schema": schema_name,
                "temporary_qdrant_collection": collection_name,
                "dense_provider_identity": dense_provider.provider_identity,
                "dense_model_identity": dense_config.model_identity,
                "sparse_provider_identity": sparse_provider.provider_identity,
                "dense_embedding_kind": (
                    "deterministic_hash"
                    if dense_provider.provider_identity == "deterministic-hash-provider-v1"
                    else "configured_provider"
                ),
            },
            "latency": {
                "wiki_routed": _latency_summary_ms(tuple(wiki_samples)),
                "workspace_wide": _latency_summary_ms(tuple(workspace_samples)),
                "paired_delta_workspace_minus_wiki": _paired_delta_summary_ms(tuple(paired_deltas)),
            },
            "retrieval_quality": {
                "metric": f"source-level Recall@{top_k} and Hit@{top_k}; authored labels",
                "wiki_routed": _quality_metrics(wiki_outcomes),
                "workspace_wide": _quality_metrics(workspace_outcomes),
            },
            "route_coverage": {
                "wiki_eligible_queries": eligible_count,
                "wiki_first_routes": wiki_route_count,
                "wiki_first_rate": wiki_route_count / eligible_count if eligible_count else 0.0,
                "route_counts": dict(sorted(route_counts.items())),
                "route_reasons": dict(sorted(route_reasons.items())),
            },
            "queries": [
                {
                    "id": query.id,
                    "category": query.category,
                    "wiki_eligible": query.wiki_eligible,
                    "relevant_documents": list(query.relevant_documents),
                    "wiki_routed": outcome_routes[query.id]["wiki"],
                    "workspace_wide": outcome_routes[query.id]["workspace"],
                }
                for query in fixture.queries
            ],
            "limitations": [
                "The authored corpus and labels do not represent production accuracy.",
                "Measurement ends before canonical source resolution, answer generation, "
                "and citation validation.",
                "A deterministic-hash dense provider is not a semantic embedding model.",
            ],
        }
    except BaseException as exc:
        primary_error = exc
    finally:
        try:
            exists = await qdrant_client.collection_exists(collection_name=collection_name)
            if exists:
                await qdrant_client.delete_collection(collection_name=collection_name)
        except Exception as exc:
            cleanup_failures.append(f"qdrant {collection_name} ({type(exc).__name__})")
        try:
            await qdrant_index.close()
        except Exception as exc:
            cleanup_failures.append(f"qdrant client ({type(exc).__name__})")
        if scoped_engine is not None:
            try:
                await scoped_engine.dispose()
            except Exception as exc:
                cleanup_failures.append(f"database pool ({type(exc).__name__})")
        if admin_engine is not None:
            try:
                await admin_engine.dispose()
            except Exception as exc:
                cleanup_failures.append(f"database pool ({type(exc).__name__})")
        if schema_created:
            cleanup_engine = create_async_engine(postgres_url, pool_pre_ping=True)
            try:
                async with cleanup_engine.begin() as connection:
                    await connection.exec_driver_sql(f'DROP SCHEMA "{schema_name}" CASCADE')
            except Exception as exc:
                cleanup_failures.append(f"postgres schema {schema_name} ({type(exc).__name__})")
            finally:
                await cleanup_engine.dispose()

    if cleanup_failures:
        raise BenchmarkCleanupError(
            "Temporary benchmark cleanup failed: " + ", ".join(cleanup_failures)
        )
    if primary_error is not None:
        raise primary_error
    if report is None:
        raise RuntimeError("The benchmark ended without a report.")
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--candidate-limit", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    args = parser.parse_args(argv)
    args.warmup = _bounded_positive_int("warmup", args.warmup, 0, MAX_WARMUP)
    args.iterations = _bounded_positive_int("iterations", args.iterations, 1, MAX_ITERATIONS)
    args.candidate_limit = _bounded_positive_int(
        "candidate-limit", args.candidate_limit, 1, MAX_CANDIDATES
    )
    args.top_k = _bounded_positive_int("top-k", args.top_k, 1, MAX_TOP_K)
    if args.top_k > args.candidate_limit:
        raise BenchmarkConfigurationError("top-k cannot exceed the fused candidate limit.")
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
        fixture = _load_fixture(args.fixture)
        postgres_url = _normalized_postgres_url(os.getenv("OPENWIKIRAG_TEST_POSTGRES_URL"))
        settings = Settings()
        qdrant_url = os.getenv("OPENWIKIRAG_TEST_QDRANT_URL", settings.qdrant_url)
        report = asyncio.run(
            _run_benchmark(
                fixture=fixture,
                postgres_url=postgres_url,
                qdrant_url=qdrant_url,
                settings=settings,
                warmup=args.warmup,
                iterations=args.iterations,
                candidate_limit=args.candidate_limit,
                top_k=args.top_k,
            )
        )
        rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return 0
    except BenchmarkConfigurationError as exc:
        sys.stderr.write(f"Benchmark configuration error: {exc}\n")
        return 2
    except BenchmarkCleanupError as exc:
        sys.stderr.write(f"Benchmark cleanup error: {exc}\n")
        return 1
    except Exception as exc:
        sys.stderr.write(
            f"Benchmark failed ({type(exc).__name__}); verify local PostgreSQL/Qdrant and retry.\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
