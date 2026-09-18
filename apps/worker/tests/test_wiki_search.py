"""Relational Wiki search projection and tenant-scoped lookup tests."""

from uuid import uuid4

import pytest

from apps.worker.tests.test_wiki_page_artifacts import PageArtifactContext
from openwikirag.application.wiki_page_artifacts import WikiPageArtifactService
from openwikirag.application.wiki_search import (
    MAX_WIKI_SEARCH_TEXT_CHARS,
    WikiPageSearchService,
    build_wiki_search_projection,
)
from openwikirag.security.authorization import Principal, Role

pytest_plugins = ("apps.worker.tests.test_wiki_page_artifacts",)


@pytest.mark.asyncio
async def test_persisted_page_is_searchable_without_reading_object_storage(
    page_artifact_context: PageArtifactContext,
) -> None:
    context = page_artifact_context
    await WikiPageArtifactService(context.session, context.storage).persist(
        tenant_id=context.tenant_id,
        document_version_id=context.document_version_id,
        normalized_artifact_id=context.normalized_artifact_id,
        generation_artifact_id=context.generation_artifact_id,
        page=context.page,
        generation=context.generation,
    )
    service = WikiPageSearchService(context.session)
    owner = Principal(str(uuid4()), str(context.tenant_id), Role.VIEWER)
    foreign = Principal(str(uuid4()), str(context.foreign_tenant_id), Role.VIEWER)

    matches = await service.search(
        principal=owner,
        query="Give me a quick overview of citation-backed knowledge",
    )
    foreign_matches = await service.search(principal=foreign, query="Overview")

    assert len(matches) == 1
    assert matches[0].document_version_id == context.document_version_id
    assert matches[0].title == "Overview"
    assert matches[0].summary_text == "The document describes citation-backed knowledge."
    assert foreign_matches == ()


def test_wiki_search_projection_is_bounded_and_includes_structured_page_fields(
    page_artifact_context: PageArtifactContext,
) -> None:
    projection = build_wiki_search_projection(
        page=page_artifact_context.page,
        generation=page_artifact_context.generation,
    )

    assert projection.title == "Overview"
    assert "Overview" in projection.search_text
    assert projection.summary_text == "The document describes citation-backed knowledge."
    assert len(projection.search_text) <= MAX_WIKI_SEARCH_TEXT_CHARS


@pytest.mark.asyncio
async def test_empty_or_filler_only_wiki_query_returns_no_hits(
    page_artifact_context: PageArtifactContext,
) -> None:
    context = page_artifact_context
    principal = Principal(str(uuid4()), str(context.tenant_id), Role.VIEWER)
    service = WikiPageSearchService(context.session)

    assert await service.search(principal=principal, query="what is") == ()
