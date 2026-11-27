"""Keep the public README concise and aligned with the current product scope."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_readme_presents_wiki_first_document_scope_and_claim_boundaries() -> None:
    readme = " ".join((ROOT / "README.md").read_text().split())

    assert "## Product flow" in readme
    assert "## Retrieval focus" in readme
    assert "## Current implementation" in readme
    assert "actions/workflows/ci.yml/badge.svg" in readme
    assert "filesystem-backed object storage" in readme
    assert "same answer workflow as typed questions" in readme
    assert "One isolated live walkthrough" in readme
    assert "Short and one-turn realtime voice paths are locally verified" in readme
    assert "General speech quality and production latency remain unverified" in readme
    assert "tenant isolation" in readme
    assert "transactional outbox delivery" in readme
    assert "no latency improvement" in readme
    assert "deterministic-hash dense provider" in readme
    assert "4 of 6 overview-eligible queries" in readme
    assert "ops/benchmark_wiki_retrieval.py" in readme
    assert "still need a paired benchmark" not in readme
    assert "Neo4j and MinIO are optional" in readme
    assert "implementation.md" not in readme
    assert "metrics.md" not in readme
