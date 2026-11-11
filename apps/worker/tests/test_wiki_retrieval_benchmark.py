"""Offline contract checks for the paired local retrieval benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from ops.benchmark_wiki_retrieval import (
    BenchmarkConfigurationError,
    _latency_summary_ms,
    _load_fixture,
    _normalized_postgres_url,
    _paired_delta_summary_ms,
    _parse_args,
    _quality_metrics,
)


def test_phase_13_4_fixture_has_bounded_labeled_overview_and_detail_queries() -> None:
    fixture = _load_fixture(
        Path(__file__).resolve().parents[3] / "evals" / "phase13_4_fixture.json"
    )

    assert len(fixture.documents) == 10
    assert len(fixture.queries) == 8
    assert sum(query.wiki_eligible for query in fixture.queries) == 6
    assert all(query.relevant_documents for query in fixture.queries)


def test_latency_summary_reports_percentiles_and_sample_count() -> None:
    result = _latency_summary_ms((0.001, 0.002, 0.003, 0.004))

    assert result["unit"] == "milliseconds"
    assert result["sample_count"] == 4
    assert result["p50"] == pytest.approx(2.5)
    assert result["p95"] == pytest.approx(3.85)


def test_paired_latency_delta_keeps_sign_for_regressions() -> None:
    result = _paired_delta_summary_ms((0.002, -0.001, 0.003))

    assert result["p50_workspace_minus_wiki"] == pytest.approx(2.0)
    assert result["mean_workspace_minus_wiki"] == pytest.approx(1.3333333333)


def test_quality_summary_reports_source_recall_and_hit_rate_by_category() -> None:
    result = _quality_metrics(
        (
            {
                "category": "overview",
                "relevant_documents": ["atlas"],
                "ranked_documents": ["atlas", "beacon"],
            },
            {
                "category": "detailed",
                "relevant_documents": ["delta", "ember"],
                "ranked_documents": ["delta"],
            },
        )
    )

    assert result["overall"]["query_count"] == 2
    assert result["overall"]["source_recall_at_k"] == pytest.approx(2 / 3)
    assert result["overall"]["source_hit_rate_at_k"] == pytest.approx(1.0)
    assert result["by_category"]["detailed"]["source_recall_at_k"] == pytest.approx(0.5)


def test_cli_rejects_top_k_above_fused_candidate_limit() -> None:
    with pytest.raises(BenchmarkConfigurationError, match="fused candidate limit"):
        _parse_args(["--candidate-limit", "4", "--top-k", "5"])


def test_benchmark_requires_an_explicit_postgres_url() -> None:
    with pytest.raises(BenchmarkConfigurationError, match="OPENWIKIRAG_TEST_POSTGRES_URL"):
        _normalized_postgres_url(None)
