"""Measure labeled retrieval against a temporary live Qdrant collection."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from qdrant_client import AsyncQdrantClient

from openwikirag.application.embeddings import EmbeddingConfig
from openwikirag.application.evaluation import EvaluationDataset, evaluate
from openwikirag.application.vector_index import VectorCollectionConfig
from openwikirag.infrastructure.ollama_embeddings import OllamaDenseEmbeddingProvider
from openwikirag.infrastructure.qdrant import QdrantCollectionConfig, QdrantVectorIndex
from openwikirag.infrastructure.reranking import SentenceTransformersReranker


async def run(args: argparse.Namespace) -> dict[str, object]:
    dataset = EvaluationDataset.model_validate_json(args.dataset.read_bytes())
    collection = VectorCollectionConfig(
        collection_name=f"owr-eval-{uuid4().hex[:12]}", dense_dimensions=768
    )
    client = AsyncQdrantClient(url=args.qdrant_url, timeout=30)
    index = QdrantVectorIndex(client, config=QdrantCollectionConfig(vector=collection))
    try:
        await index.ensure_schema()
        report = await evaluate(
            dataset,
            k=3,
            dense_provider=OllamaDenseEmbeddingProvider(
                model="nomic-embed-text:v1.5",
                digest=args.digest,
                base_url=args.ollama_url,
                timeout_seconds=60,
            ),
            dense_config=EmbeddingConfig(
                model_identity=f"nomic-embed-text:v1.5@{args.digest}", dimensions=768
            ),
            collection=collection,
            candidate_index=index,
            point_writer=index,
            reranker=SentenceTransformersReranker(
                model="cross-encoder/ms-marco-MiniLM-L2-v2", revision=args.reranker_revision
            ),
            rerank_window=40,
            measure_latency=True,
        )
        report["index_backend"] = "live-qdrant"
        report["collection_geometry"] = "dense:768-cosine,sparse:hash-dot"
        return report
    finally:
        try:
            if await client.collection_exists(collection_name=collection.collection_name):
                await client.delete_collection(collection_name=collection.collection_name)
        finally:
            await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("evals/retrieval_multichunk.json"))
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--reranker-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(run(args))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary_keys = ("aggregate", "latency_ms", "documents", "chunks", "queries")
    print(json.dumps({key: report[key] for key in summary_keys}, indent=2))


if __name__ == "__main__":
    main()
