from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest

from openwikirag.application.embeddings import (
    DenseEmbedding,
    DenseEmbeddingProvider,
    DeterministicHashEmbeddingProvider,
    EmbeddingConfig,
    EmbeddingRequest,
)
from openwikirag.application.evaluation import EvaluationDataset, evaluate, rank_metrics
from openwikirag.application.vector_index import VectorPoint, VectorUpsertResult


def test_rank_metrics_known_positions_and_graded_discount() -> None:
    result = rank_metrics(["noise", "a", "b"], {"a": 3, "b": 1}, k=2)
    assert result["recall"] == 0.5 and result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx((7 / 1.584962500721156) / (7 + 1 / 1.584962500721156))
    assert rank_metrics(["a", "b"], {"a": 3, "b": 1}, k=2) == {"recall": 1, "mrr": 1, "ndcg": 1}
    assert rank_metrics([], {"a": 1}, k=3) == {"recall": 0, "mrr": 0, "ndcg": 0}


def test_invalid_judgments_and_duplicates_are_rejected() -> None:
    for ranking, grades, k in [
        (["a", "a"], {"a": 1}, 2),
        ([], {"a": 0}, 2),
        ([], {"a": 4}, 2),
        ([], {"a": 1}, 0),
    ]:
        with pytest.raises(ValueError):
            rank_metrics(ranking, grades, k=k)


async def test_authored_fixture_runs_deterministic_baselines() -> None:
    dataset = EvaluationDataset.model_validate_json(Path("evals/retrieval.json").read_bytes())
    first = await evaluate(dataset)
    assert first == await evaluate(dataset)
    assert first["queries"] == 8 and first["documents"] == 10
    assert (
        first["dataset_sha256"]
        == "38c20af52d5d98ee8979124f8e3792604e17fc31041910e7f02e754f91bad9a9"
    )
    assert "chunks" not in first
    assert first["reranker"] is None
    rows = first["per_query"]
    assert isinstance(rows, list)
    exact = [row for row in rows if row["query_id"] == "q6" and row["mode"] == "sparse"][0]
    assert exact["ranking"][0] == "code"


async def test_multichunk_fixture_reports_document_and_passage_quality() -> None:
    dataset = EvaluationDataset.model_validate_json(
        Path("evals/retrieval_multichunk.json").read_bytes()
    )
    result = await evaluate(dataset)

    assert result["documents"] == 20
    assert result["chunks"] == 50
    assert result["queries"] == 30
    assert result["candidate_window"] == 50
    aggregate = result["aggregate"]
    assert isinstance(aggregate, dict)
    assert 0 <= aggregate["sparse"]["evidence_recall"] <= 1
    rows = result["per_query"]
    assert isinstance(rows, list)
    assert all("evidence_recall" in row for row in rows)
    assert all(len(row["ranking"]) == len(set(row["ranking"])) for row in rows)


def test_multichunk_fixture_rejects_bad_evidence_labels() -> None:
    dataset = EvaluationDataset.model_validate_json(
        Path("evals/retrieval_multichunk.json").read_bytes()
    )
    bad = dataset.model_dump()
    bad["queries"][0]["evidence_phrases"] = {"fruit": "Bananas grow"}
    with pytest.raises(ValueError, match="Evidence phrases require relevant"):
        EvaluationDataset.model_validate(bad)

    bad = dataset.model_dump()
    bad["queries"][0]["evidence_phrases"] = {"rotation": "invented evidence"}
    with pytest.raises(ValueError, match="Evidence phrase is missing"):
        EvaluationDataset.model_validate(bad)


async def test_rerank_window_bounds_model_calls_on_multichunk_fixture() -> None:
    dataset = EvaluationDataset.model_validate_json(
        Path("evals/retrieval_multichunk.json").read_bytes()
    )

    class RecordingReranker:
        identity = "recording-reranker-v1"

        def __init__(self) -> None:
            self.pair_counts: list[int] = []

        async def score(self, pairs: tuple[tuple[str, str], ...]) -> tuple[float, ...]:
            self.pair_counts.append(len(pairs))
            return tuple(float(-index) for index in range(len(pairs)))

    reranker = RecordingReranker()
    result = await evaluate(dataset, reranker=reranker, rerank_window=40)

    assert result["rerank_candidate_window"] == 40
    assert len(reranker.pair_counts) == 30
    assert all(1 <= count <= 40 for count in reranker.pair_counts)
    aggregate = result["aggregate"]
    assert isinstance(aggregate, dict)
    assert "reranked" in aggregate


async def test_rerank_window_rejects_missing_provider_and_invalid_bounds() -> None:
    dataset = EvaluationDataset.model_validate_json(Path("evals/retrieval.json").read_bytes())

    class Reranker:
        identity = "recording-reranker-v1"

        async def score(self, pairs: tuple[tuple[str, str], ...]) -> tuple[float, ...]:
            return tuple(0.0 for _ in pairs)

    with pytest.raises(ValueError, match="requires a reranker"):
        await evaluate(dataset, rerank_window=3)
    with pytest.raises(ValueError, match="between k and 100"):
        await evaluate(dataset, reranker=Reranker(), rerank_window=2)
    with pytest.raises(ValueError, match="exceeds the indexed candidate count"):
        await evaluate(dataset, reranker=Reranker(), rerank_window=11)


async def test_evaluation_injects_one_dense_provider_for_documents_and_queries() -> None:
    dataset = EvaluationDataset.model_validate_json(Path("evals/retrieval.json").read_bytes())
    baseline = DeterministicHashEmbeddingProvider()

    class RecordingProvider:
        provider_identity = "recording-embedding-provider-v1"

        def __init__(self, wrapped: DenseEmbeddingProvider) -> None:
            self.wrapped = wrapped
            self.requests: list[str] = []

        async def embed(self, request: EmbeddingRequest) -> DenseEmbedding:
            self.requests.append(request.text)
            return await self.wrapped.embed(request)

    provider = RecordingProvider(baseline)
    result = await evaluate(
        dataset,
        dense_provider=provider,
        dense_config=EmbeddingConfig(model_identity="recorded-hash-v1", dimensions=128),
    )

    assert result["dense_model"] == "recorded-hash-v1"
    assert result["dense_provider"] == provider.provider_identity
    assert len(provider.requests) > len(dataset.documents)
    assert all(isinstance(text, str) and text for text in provider.requests)


async def test_evaluation_preserves_deterministic_output_when_provider_is_explicit() -> None:
    dataset = EvaluationDataset.model_validate_json(Path("evals/retrieval.json").read_bytes())
    implicit = await evaluate(dataset)
    explicit = await evaluate(
        dataset,
        dense_provider=DeterministicHashEmbeddingProvider(),
        dense_config=EmbeddingConfig(),
    )

    assert explicit == implicit


async def test_external_index_is_written_and_timed_without_changing_quality_definitions() -> None:
    dataset = EvaluationDataset.model_validate_json(Path("evals/retrieval.json").read_bytes())

    class EmptyIndex:
        def __init__(self) -> None:
            self.written: list[str] = []

        async def upsert(self, point: VectorPoint) -> VectorUpsertResult:
            point_id = point.point_id
            self.written.append(point_id)
            return VectorUpsertResult(point_id=point_id, status="created")

        async def search_dense(self, **kwargs: object) -> tuple[()]:
            return ()

        async def search_sparse(self, **kwargs: object) -> tuple[()]:
            return ()

        async def get(self, *, point_id: str, tenant_id: UUID) -> VectorPoint | None:
            return None

    index = EmptyIndex()
    with pytest.raises(ValueError, match="candidate index and point writer"):
        await evaluate(dataset, candidate_index=index)
    report = await evaluate(
        dataset, candidate_index=index, point_writer=index, measure_latency=True
    )

    assert len(index.written) == 10
    assert len(set(index.written)) == 10
    aggregate = cast(dict[str, Any], report["aggregate"])
    latency = cast(dict[str, Any], report["latency_ms"])
    assert aggregate["dense"]["recall"] == 0
    assert latency["hybrid"]["samples"] == 8
    assert latency["hybrid"]["p95"] >= 0
