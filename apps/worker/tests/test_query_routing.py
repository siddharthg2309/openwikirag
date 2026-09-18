"""Route overview, detailed, relation, and fallback queries without an LLM call."""

from uuid import UUID, uuid4

import pytest

from apps.worker.tests.test_vector_index import _request as make_vector_request
from openwikirag.application.embeddings import EmbeddingConfig
from openwikirag.application.query_routing import (
    QueryRoutePlanner,
    is_overview_query,
    is_relation_query,
)
from openwikirag.application.retrieval import (
    CandidateRetrievalConfig,
    CandidateRetrievalResult,
    CandidateRetrievalService,
    InMemoryCandidateIndex,
    SearchFilters,
    SearchRequest,
)
from openwikirag.application.search import SearchService
from openwikirag.application.sparse import SparseEmbeddingConfig
from openwikirag.application.vector_index import VectorCollectionConfig
from openwikirag.application.wiki_search import (
    WikiPageSearchDependencyError,
    WikiPageSearchHit,
)
from openwikirag.security.authorization import Principal, Role


class FakeWikiSearch:
    def __init__(self, hits: tuple[WikiPageSearchHit, ...]) -> None:
        self.hits = hits
        self.calls = 0

    async def search(self, **_: object) -> tuple[WikiPageSearchHit, ...]:
        self.calls += 1
        return self.hits


class UnavailableWikiSearch:
    async def search(self, **_: object) -> tuple[WikiPageSearchHit, ...]:
        raise WikiPageSearchDependencyError("index unavailable")


class EmptyRecordingRetrieval:
    def __init__(self) -> None:
        self.requests: list[SearchRequest] = []

    async def retrieve(self, request: SearchRequest) -> CandidateRetrievalResult:
        self.requests.append(request)
        return CandidateRetrievalResult(
            tenant_id=request.tenant_id,
            normalized_query=request.normalized_query,
            query_checksum_sha256=request.query_checksum_sha256,
            mode=request.mode,
            candidate_limit=request.candidate_limit,
        )


def _principal(tenant_id: UUID | None = None) -> Principal:
    return Principal(
        subject_id=str(uuid4()),
        tenant_id=str(tenant_id or uuid4()),
        role=Role.VIEWER,
    )


def _wiki_hit(document_version_id: UUID | None = None) -> WikiPageSearchHit:
    return WikiPageSearchHit(
        artifact_id=uuid4(),
        document_version_id=document_version_id or uuid4(),
        title="OpenWikiRAG overview",
        summary_text="A structured, source-grounded knowledge system.",
        score=1.0,
        review_status="approved",
    )


@pytest.mark.parametrize(
    "query",
    (
        "Give me a quick overview of OpenWikiRAG",
        "Summarize OpenWikiRAG",
        "What is OpenWikiRAG?",
    ),
)
def test_short_overview_queries_use_wiki_route(query: str) -> None:
    assert is_overview_query(query)


@pytest.mark.parametrize(
    "query",
    (
        "How does the ingestion pipeline work?",
        "Compare dense and sparse retrieval in detail",
        "What is the exact retry sequence?",
    ),
)
def test_detailed_queries_stay_on_full_rag(query: str) -> None:
    assert not is_overview_query(query)


@pytest.mark.parametrize(
    "query",
    (
        "How are Aurora and Borealis related?",
        "Explain the relationship between the API and the worker",
    ),
)
def test_relation_intent_is_detected(query: str) -> None:
    assert is_relation_query(query)


@pytest.mark.asyncio
async def test_overview_route_shortlists_only_matching_wiki_versions() -> None:
    principal = _principal()
    tenant_id = UUID(principal.tenant_id)
    page = _wiki_hit()
    wiki = FakeWikiSearch((page,))
    route = await QueryRoutePlanner().plan(
        principal=principal,
        request=SearchRequest(
            tenant_id=tenant_id,
            query="What is OpenWikiRAG?",
        ),
        wiki_search=wiki,  # type: ignore[arg-type]
        graph_available=False,
    )

    assert route.kind == "wiki_first"
    assert route.reason == "overview_match"
    assert route.document_version_ids == (page.document_version_id,)
    assert route.wiki_artifact_ids == (page.artifact_id,)
    assert wiki.calls == 1


@pytest.mark.asyncio
async def test_overview_with_user_filters_preserves_full_rag_scope() -> None:
    principal = _principal()
    wiki = FakeWikiSearch((_wiki_hit(),))
    route = await QueryRoutePlanner().plan(
        principal=principal,
        request=SearchRequest(
            tenant_id=uuid4(),
            query="What is OpenWikiRAG?",
            filters=SearchFilters(document_ids=(uuid4(),)),
        ),
        wiki_search=wiki,  # type: ignore[arg-type]
        graph_available=False,
    )

    assert route.kind == "tenant_rag"
    assert route.reason == "overview_filtered"
    assert not route.document_version_ids
    assert wiki.calls == 0


@pytest.mark.asyncio
async def test_relation_route_adds_only_one_hop_when_graph_is_available() -> None:
    principal = _principal()
    request = SearchRequest(
        tenant_id=uuid4(),
        query="How are Aurora and Borealis related?",
    )
    planner = QueryRoutePlanner()
    with_graph = await planner.plan(
        principal=principal,
        request=request,
        wiki_search=None,
        graph_available=True,
    )
    without_graph = await planner.plan(
        principal=principal,
        request=request,
        wiki_search=None,
        graph_available=False,
    )

    assert (with_graph.kind, with_graph.graph_hops) == ("graph_rag", 1)
    assert (without_graph.kind, without_graph.graph_hops) == ("tenant_rag", 0)
    assert without_graph.reason == "graph_unavailable"


@pytest.mark.asyncio
async def test_empty_wiki_scoped_retrieval_falls_back_to_tenant_rag() -> None:
    principal = _principal()
    tenant_id = uuid4()
    page = _wiki_hit()
    wiki = FakeWikiSearch((page,))
    retrieval = EmptyRecordingRetrieval()
    service = SearchService(
        retrieval,  # type: ignore[arg-type]
        resolver=None,  # type: ignore[arg-type]
        wiki_search=wiki,  # type: ignore[arg-type]
    )
    result, route = await service.retrieve_for_answer(
        principal=Principal(principal.subject_id, str(tenant_id), Role.VIEWER),
        request=SearchRequest(tenant_id=tenant_id, query="What is OpenWikiRAG?"),
    )

    assert len(retrieval.requests) == 2
    assert retrieval.requests[0].filters.document_version_ids == (page.document_version_id,)
    assert retrieval.requests[1].filters == SearchFilters()
    assert route.kind == "tenant_rag"
    assert route.reason == "overview_no_source_candidates"
    assert result.candidate_limit == 20


@pytest.mark.asyncio
async def test_wiki_scoped_source_candidates_avoid_full_corpus_retry() -> None:
    tenant_id = uuid4()
    version_id = uuid4()
    collection = VectorCollectionConfig(dense_dimensions=8, sparse_index_space_size=32)
    point = (
        await make_vector_request(
            tenant_id=tenant_id,
            document_version_id=version_id,
            text="OpenWikiRAG is a structured knowledge system.",
            collection=collection,
        )
    ).build_point()
    retrieval = CandidateRetrievalService(
        InMemoryCandidateIndex((point,)),
        config=CandidateRetrievalConfig(
            dense=EmbeddingConfig(model_identity="dense-test-v1", dimensions=8),
            sparse=SparseEmbeddingConfig(
                model_identity="sparse-test-v1",
                index_space_size=32,
            ),
            collection=collection,
        ),
    )
    wiki = FakeWikiSearch((_wiki_hit(version_id),))
    service = SearchService(
        retrieval,
        resolver=None,  # type: ignore[arg-type]
        wiki_search=wiki,  # type: ignore[arg-type]
    )
    candidates, route = await service.retrieve_for_answer(
        principal=_principal(tenant_id),
        request=SearchRequest(
            tenant_id=tenant_id,
            query="What is OpenWikiRAG?",
            mode="sparse",
        ),
    )

    assert route.kind == "wiki_first"
    assert route.reason == "overview_match"
    assert candidates.sparse_candidates
    assert all(
        item.payload.document_version_id == version_id
        for item in candidates.sparse_candidates
    )


@pytest.mark.asyncio
async def test_no_wiki_match_uses_one_unrestricted_rag_retrieval() -> None:
    principal = _principal()
    tenant_id = uuid4()
    retrieval = EmptyRecordingRetrieval()
    service = SearchService(
        retrieval,  # type: ignore[arg-type]
        resolver=None,  # type: ignore[arg-type]
        wiki_search=FakeWikiSearch(()),  # type: ignore[arg-type]
    )
    _, route = await service.retrieve_for_answer(
        principal=Principal(principal.subject_id, str(tenant_id), Role.VIEWER),
        request=SearchRequest(tenant_id=tenant_id, query="What is OpenWikiRAG?"),
    )

    assert len(retrieval.requests) == 1
    assert retrieval.requests[0].filters == SearchFilters()
    assert route.kind == "tenant_rag"
    assert route.reason == "overview_no_match"


@pytest.mark.asyncio
async def test_unavailable_wiki_index_degrades_to_full_rag() -> None:
    principal = _principal()
    tenant_id = UUID(principal.tenant_id)
    retrieval = EmptyRecordingRetrieval()
    service = SearchService(
        retrieval,  # type: ignore[arg-type]
        resolver=None,  # type: ignore[arg-type]
        wiki_search=UnavailableWikiSearch(),  # type: ignore[arg-type]
    )
    _, route = await service.retrieve_for_answer(
        principal=principal,
        request=SearchRequest(tenant_id=tenant_id, query="What is OpenWikiRAG?"),
    )

    assert route.kind == "tenant_rag"
    assert route.reason == "overview_index_unavailable"
    assert len(retrieval.requests) == 1
    assert retrieval.requests[0].filters == SearchFilters()
