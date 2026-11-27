"""Small reproducible retrieval evaluations; not a production-quality claim."""

import hashlib
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from typing import Self
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openwikirag.application.chunking import HierarchicalChunker
from openwikirag.application.embeddings import (
    DenseEmbeddingProvider,
    DeterministicHashEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingRequest,
)
from openwikirag.application.extraction import PlainTextExtractor
from openwikirag.application.fusion import ReciprocalRankFusionService, RrfFusionConfig
from openwikirag.application.metadata import DeterministicMetadataExtractor
from openwikirag.application.reranking import PairwiseReranker
from openwikirag.application.retrieval import (
    CandidateIndex,
    CandidateRetrievalConfig,
    CandidateRetrievalService,
    InMemoryCandidateIndex,
    RetrievalMode,
    SearchRequest,
)
from openwikirag.application.sparse import (
    DeterministicHashSparseEmbeddingProvider,
    SparseEmbeddingRequest,
)
from openwikirag.application.vector_index import (
    VectorCollectionConfig,
    VectorIndex,
    VectorPointRequest,
)


class JudgedQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=4096)
    grades: dict[str, int]
    evidence_phrases: dict[str, str] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    documents: dict[str, str]
    queries: tuple[JudgedQuery, ...]
    index_all_chunks: bool = False

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if not 1 <= len(self.documents) <= 100 or not 1 <= len(self.queries) <= 100:
            raise ValueError("Evaluation supports 1–100 documents and queries.")
        if len({query.id for query in self.queries}) != len(self.queries):
            raise ValueError("Duplicate query ids.")
        if any(
            not key or not text.strip() or len(text) > 8000 for key, text in self.documents.items()
        ):
            raise ValueError("Invalid document text.")
        for query in self.queries:
            rank_metrics((), query.grades, k=1)
            if not set(query.grades) <= self.documents.keys():
                raise ValueError("Judgments reference missing documents.")
            if not set(query.evidence_phrases) <= {
                label for label, grade in query.grades.items() if grade > 0
            }:
                raise ValueError("Evidence phrases require relevant document judgments.")
            if any(
                not phrase.strip() or phrase not in self.documents[label]
                for label, phrase in query.evidence_phrases.items()
            ):
                raise ValueError("Evidence phrase is missing from its source document.")
        return self


def rank_metrics(ranking: Sequence[str], grades: Mapping[str, int], *, k: int) -> dict[str, float]:
    if type(k) is not int or not 1 <= k <= 100 or len(set(ranking)) != len(ranking):
        raise ValueError("Invalid cutoff or repeated ranking id.")
    if (
        not grades
        or any(type(grade) is not int or not 0 <= grade <= 3 for grade in grades.values())
        or not any(grades.values())
    ):
        raise ValueError("Expected graded judgments with at least one relevant document.")
    top = ranking[:k]
    relevant = {key for key, grade in grades.items() if grade > 0}
    hits = [i for i, key in enumerate(top, 1) if key in relevant]
    dcg = sum((2 ** grades.get(key, 0) - 1) / math.log2(i + 1) for i, key in enumerate(top, 1))
    ideal = sum(
        (2**grade - 1) / math.log2(i + 1)
        for i, grade in enumerate(sorted(grades.values(), reverse=True)[:k], 1)
    )
    return {
        "recall": len(hits) / len(relevant),
        "mrr": 1 / hits[0] if hits else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


async def evaluate(
    dataset: EvaluationDataset,
    *,
    k: int = 3,
    reranker: PairwiseReranker | None = None,
    rerank_window: int | None = None,
    dense_provider: DenseEmbeddingProvider | None = None,
    dense_config: EmbeddingConfig | None = None,
    collection: VectorCollectionConfig | None = None,
    candidate_index: CandidateIndex | None = None,
    point_writer: VectorIndex | None = None,
    measure_latency: bool = False,
) -> dict[str, object]:
    dataset = EvaluationDataset.model_validate(dataset.model_dump())
    rank_metrics((), dataset.queries[0].grades, k=k)
    if rerank_window is not None and (
        reranker is None or type(rerank_window) is not int or not k <= rerank_window <= 100
    ):
        raise ValueError("Rerank window requires a reranker and must be between k and 100.")
    resolved_dense_config = dense_config or EmbeddingConfig()
    resolved_dense_provider = dense_provider or DeterministicHashEmbeddingProvider()
    if (candidate_index is None) != (point_writer is None):
        raise ValueError("External evaluation index requires candidate index and point writer.")
    resolved_collection = collection or VectorCollectionConfig(
        dense_dimensions=resolved_dense_config.dimensions
    )
    config = CandidateRetrievalConfig(
        dense=resolved_dense_config,
        collection=resolved_collection,
    )
    tenant_id = uuid5(NAMESPACE_URL, "openwikirag:eval")
    points, labels, texts = [], {}, {}
    for label, text in sorted(dataset.documents.items()):
        document = PlainTextExtractor().extract(text.encode())
        document_chunks = HierarchicalChunker().chunk(document).chunks
        if not dataset.index_all_chunks and document_chunks[0].text != document.text:
            raise ValueError("Evaluation fixture must fit a single canonical parent chunk.")
        for chunk in document_chunks if dataset.index_all_chunks else document_chunks[:1]:
            dense = await resolved_dense_provider.embed(
                EmbeddingRequest(
                    text=chunk.text,
                    input_checksum_sha256=chunk.content_checksum_sha256,
                    config=config.dense,
                )
            )
            sparse = await DeterministicHashSparseEmbeddingProvider().embed(
                SparseEmbeddingRequest(
                    text=chunk.text,
                    input_checksum_sha256=chunk.content_checksum_sha256,
                    config=config.sparse,
                )
            )
            point = VectorPointRequest(
                tenant_id=tenant_id,
                document_id=uuid5(tenant_id, label),
                document_version_id=uuid5(tenant_id, label + ":1"),
                chunk=chunk,
                metadata=DeterministicMetadataExtractor().extract(document=document),
                pipeline_version="ingestion-v1",
                collection=config.collection,
                dense=dense,
                sparse=sparse,
            ).build_point()
            points.append(point)
            labels[point.point_id], texts[point.point_id] = label, chunk.text
    if len(points) > 100:
        raise ValueError("Evaluation supports at most 100 indexed chunks.")
    if rerank_window is not None and rerank_window > len(points):
        raise ValueError("Rerank window exceeds the indexed candidate count.")
    if point_writer is not None:
        for point in points:
            await point_writer.upsert(point)
    for query in dataset.queries:
        for label, phrase in query.evidence_phrases.items():
            if not any(
                labels[point.point_id] == label and phrase in texts[point.point_id]
                for point in points
            ):
                raise ValueError(f"Evidence phrase for {query.id} crosses chunk boundaries.")
    service = CandidateRetrievalService(
        candidate_index or InMemoryCandidateIndex(points),
        config=config,
        dense_provider=resolved_dense_provider,
    )
    rows: list[dict[str, object]] = []
    totals: dict[str, list[dict[str, float]]] = {mode: [] for mode in ("dense", "sparse", "hybrid")}
    if reranker:
        totals["reranked"] = []
    timings: dict[str, list[float]] = {mode: [] for mode in totals}
    if measure_latency:
        first_query = dataset.queries[0]
        warmup_modes: tuple[RetrievalMode, ...] = ("dense", "sparse", "hybrid")
        for mode in warmup_modes:
            await service.retrieve(
                SearchRequest(
                    tenant_id=tenant_id,
                    query=first_query.text,
                    mode=mode,
                    candidate_limit=len(points),
                )
            )
        if reranker:
            await reranker.score(((first_query.text, texts[points[0].point_id]),))
    for query in dataset.queries:
        for mode in ("dense", "sparse", "hybrid"):
            request = SearchRequest(
                tenant_id=tenant_id, query=query.text, mode=mode, candidate_limit=len(points)
            )
            started = time.perf_counter() if measure_latency else 0.0
            result = await service.retrieve(request)
            fused = ReciprocalRankFusionService(RrfFusionConfig(fused_limit=len(points))).fuse(
                result
            )
            retrieval_seconds = time.perf_counter() - started if measure_latency else 0.0
            if measure_latency:
                timings[mode].append(retrieval_seconds * 1000)
            ids = [candidate.point_id for candidate in fused.candidates]
            ranking = list(dict.fromkeys(labels[item] for item in ids[:k]))
            metrics = rank_metrics(ranking, query.grades, k=k)
            if query.evidence_phrases:
                metrics["evidence_recall"] = sum(
                    any(labels[item] == label and phrase in texts[item] for item in ids[:k])
                    for label, phrase in query.evidence_phrases.items()
                ) / len(query.evidence_phrases)
            totals[mode].append(metrics)
            rows.append({"query_id": query.id, "mode": mode, "ranking": ranking[:k], **metrics})
            if mode == "hybrid" and reranker:
                rerank_ids = ids[:rerank_window] if rerank_window is not None else ids
                scores = await reranker.score(
                    tuple((request.normalized_query, texts[item]) for item in rerank_ids)
                )
                if len(scores) != len(rerank_ids) or any(
                    not math.isfinite(score) for score in scores
                ):
                    raise ValueError("Invalid reranker scores.")
                if measure_latency:
                    timings["reranked"].append((time.perf_counter() - started) * 1000)
                reranked_ids = [
                    rerank_ids[index]
                    for index in sorted(range(len(rerank_ids)), key=lambda i: (-scores[i], i))
                ]
                ranking = list(dict.fromkeys(labels[item] for item in reranked_ids[:k]))
                metrics = rank_metrics(ranking, query.grades, k=k)
                if query.evidence_phrases:
                    metrics["evidence_recall"] = sum(
                        any(
                            labels[item] == label and phrase in texts[item]
                            for item in reranked_ids[:k]
                        )
                        for label, phrase in query.evidence_phrases.items()
                    ) / len(query.evidence_phrases)
                totals["reranked"].append(metrics)
                rows.append(
                    {"query_id": query.id, "mode": "reranked", "ranking": ranking[:k], **metrics}
                )
    report: dict[str, object] = {
        "dataset": dataset.name,
        "dataset_sha256": hashlib.sha256(
            dataset.model_dump_json(exclude_defaults=True).encode()
        ).hexdigest(),
        "documents": len(dataset.documents),
        **({"chunks": len(points)} if dataset.index_all_chunks else {}),
        "queries": len(dataset.queries),
        "k": k,
        "candidate_window": len(points),
        "dense_model": config.dense.model_identity,
        "dense_provider": resolved_dense_provider.provider_identity,
        "sparse_model": config.sparse.model_identity,
        "reranker": reranker.identity if reranker else None,
        **({"rerank_candidate_window": rerank_window} if rerank_window is not None else {}),
        "scope": "Authored development regression fixture; not held-out enterprise quality.",
        "aggregate": {
            mode: {
                metric: sum(row[metric] for row in values) / len(values)
                for metric in ("recall", "mrr", "ndcg")
            }
            | (
                {"evidence_recall": sum(row["evidence_recall"] for row in values) / len(values)}
                if all("evidence_recall" in row for row in values)
                else {}
            )
            for mode, values in totals.items()
        },
        "per_query": rows,
    }
    if measure_latency:
        report["latency_ms"] = {
            mode: {
                "samples": len(values),
                "min": min(values),
                "p50": statistics.median(values),
                "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
                "mean": statistics.fmean(values),
                "max": max(values),
            }
            for mode, values in timings.items()
        }
        report["latency_scope"] = (
            "One warm-up query per retrieval mode and one reranker pair, then one local "
            "measured pass; query embedding, index search, fusion, and optional reranking; "
            "excludes indexing and answer generation."
        )
    return report
