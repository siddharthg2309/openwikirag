"""Transparent, deterministic routing policy for Wiki-first grounded answers."""

import re
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from openwikirag.application.retrieval import SearchFilters, SearchRequest
from openwikirag.application.wiki_search import WikiPageSearchService
from openwikirag.security.authorization import Principal

RouteKind = Literal["wiki_first", "tenant_rag", "graph_rag"]
RouteReason = Literal[
    "overview_match",
    "overview_no_match",
    "overview_no_source_candidates",
    "overview_filtered",
    "overview_index_unavailable",
    "detailed_or_ambiguous",
    "relation_intent",
    "graph_unavailable",
    "explicit_graph_request",
]

_DETAIL_MARKERS = re.compile(
    r"\b(?:exact|step(?:s|-by-step)?|how|why|compare|difference|versus|vs|all|"
    r"list|detailed|specific|according to|prove|evidence)\b",
    re.IGNORECASE,
)
_OVERVIEW_MARKERS = re.compile(
    r"\b(?:overview|summary|summari[sz]e|high[- ]level|quick look|"
    r"introduce me to|tell me about)\b",
    re.IGNORECASE,
)
_RELATION_MARKERS = re.compile(
    r"\b(?:relationship(?:s)?|relation(?:s)? between|related(?: to)?|connected to|"
    r"connection between|dependency between|depend on each other)\b",
    re.IGNORECASE,
)
_RELATION_VERB_PATTERN = re.compile(
    r"\bhow\s+(?:does|do|is|are)\b.{1,240}\b(?:relate|connect|depend)\b",
    re.IGNORECASE,
)
_DEFINITION_PATTERN = re.compile(r"^\s*(?:what|who)\s+is\b", re.IGNORECASE)


class QueryRoutePlan(BaseModel):
    """Checkpoint-safe routing metadata; source chunks remain answer evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: RouteKind
    reason: RouteReason
    document_version_ids: tuple[UUID, ...] = Field(default=(), max_length=5)
    wiki_artifact_ids: tuple[UUID, ...] = Field(default=(), max_length=5)
    graph_hops: int = Field(default=0, ge=0, le=2)


class QueryRoutePlanner:
    """Use explicit lexical intent rules; do not spend an LLM call classifying."""

    MAX_WIKI_VERSIONS = 5

    async def plan(
        self,
        *,
        principal: Principal,
        request: SearchRequest,
        wiki_search: WikiPageSearchService | None,
        graph_available: bool,
        explicit_graph_hops: int = 0,
    ) -> QueryRoutePlan:
        query = request.normalized_query
        if explicit_graph_hops:
            return QueryRoutePlan(
                kind="graph_rag",
                reason="explicit_graph_request",
                graph_hops=explicit_graph_hops,
            )
        if is_relation_query(query):
            if graph_available:
                return QueryRoutePlan(
                    kind="graph_rag",
                    reason="relation_intent",
                    graph_hops=1,
                )
            return QueryRoutePlan(kind="tenant_rag", reason="graph_unavailable")

        if not is_overview_query(query):
            return QueryRoutePlan(kind="tenant_rag", reason="detailed_or_ambiguous")
        if request.filters != SearchFilters():
            return QueryRoutePlan(kind="tenant_rag", reason="overview_filtered")
        if wiki_search is None:
            return QueryRoutePlan(kind="tenant_rag", reason="overview_index_unavailable")

        pages = await wiki_search.search(
            principal=principal,
            query=query,
            limit=self.MAX_WIKI_VERSIONS,
        )
        versions: list[UUID] = []
        artifacts: list[UUID] = []
        for page in pages:
            if page.document_version_id not in versions:
                versions.append(page.document_version_id)
                artifacts.append(page.artifact_id)
            if len(versions) >= self.MAX_WIKI_VERSIONS:
                break
        if not versions:
            return QueryRoutePlan(kind="tenant_rag", reason="overview_no_match")
        return QueryRoutePlan(
            kind="wiki_first",
            reason="overview_match",
            document_version_ids=tuple(versions),
            wiki_artifact_ids=tuple(artifacts),
        )


def is_relation_query(query: str) -> bool:
    return bool(_RELATION_MARKERS.search(query) or _RELATION_VERB_PATTERN.search(query))


def is_overview_query(query: str) -> bool:
    """Recognize short summaries; detailed asks deliberately stay on full RAG."""

    if _DETAIL_MARKERS.search(query):
        return False
    if _OVERVIEW_MARKERS.search(query):
        return len(query) <= 512
    return bool(_DEFINITION_PATTERN.search(query)) and len(query) <= 240
