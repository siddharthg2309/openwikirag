"""Tenant-scoped lexical lookup over rebuildable Wiki page projections."""

import re
import unicodedata
from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from openwikirag.application.wiki import WikiPage
from openwikirag.application.wiki_generation import WikiGenerationResult
from openwikirag.infrastructure.database import set_tenant_context
from openwikirag.infrastructure.repositories.wiki_page_artifacts import (
    WikiPageArtifactRepository,
)
from openwikirag.security.authorization import AuthorizationService, Permission, Principal

MAX_WIKI_SEARCH_TEXT_CHARS = 32_768
MAX_WIKI_SUMMARY_CHARS = 2_000
MAX_WIKI_TITLE_CHARS = 1_024
MAX_WIKI_SEARCH_RESULTS = 10
_ENGLISH_QUERY_FILLER = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "can",
        "do",
        "does",
        "for",
        "give",
        "high",
        "how",
        "i",
        "in",
        "introduce",
        "is",
        "it",
        "level",
        "look",
        "me",
        "of",
        "overview",
        "on",
        "or",
        "please",
        "quick",
        "summarise",
        "summarize",
        "summary",
        "tell",
        "the",
        "to",
        "what",
        "who",
        "with",
    }
)


class WikiPageSearchError(Exception):
    """Base error for the Wiki page lookup boundary."""


class WikiPageSearchInputError(WikiPageSearchError):
    """Raised when the query or result window is outside its bounds."""


class WikiPageSearchDependencyError(WikiPageSearchError):
    """Raised when the optional Wiki lexical index cannot be queried."""


class WikiPageSearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: UUID
    document_version_id: UUID
    title: str = Field(min_length=1, max_length=MAX_WIKI_TITLE_CHARS)
    summary_text: str | None = Field(default=None, max_length=MAX_WIKI_SUMMARY_CHARS)
    score: float = Field(ge=0, allow_inf_nan=False)
    review_status: str = Field(min_length=1, max_length=16)


@dataclass(frozen=True, slots=True)
class WikiSearchProjection:
    """Small relational search fields derived from the immutable page package."""

    title: str
    search_text: str
    summary_text: str | None


def build_wiki_search_projection(
    *, page: WikiPage, generation: WikiGenerationResult
) -> WikiSearchProjection:
    """Build a bounded lexical projection; it is never canonical answer evidence."""

    title = _normalize_space(page.title)[:MAX_WIKI_TITLE_CHARS]
    summary = generation.content.summary
    summary_text = _normalize_space(summary.text)[:MAX_WIKI_SUMMARY_CHARS] if summary else None
    parts = [title]
    if summary_text:
        parts.append(summary_text)
    for section in page.sections:
        parts.extend(section.section_path)
        parts.append(section.title)
    for definition in (*page.definitions, *generation.content.definitions):
        parts.extend((definition.term, definition.definition))
    for reference in (*page.references, *generation.content.references):
        parts.extend((reference.label, reference.target))

    bounded: list[str] = []
    remaining = MAX_WIKI_SEARCH_TEXT_CHARS
    for part in parts:
        normalized = _normalize_space(part)
        if not normalized or remaining <= 0:
            continue
        piece = normalized[:remaining]
        bounded.append(piece)
        remaining -= len(piece) + 1
    return WikiSearchProjection(
        title=title,
        search_text=" ".join(bounded),
        summary_text=summary_text,
    )


class WikiPageSearchService:
    """Search page projections without loading page objects from blob storage."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._artifacts = WikiPageArtifactRepository(session)

    async def search(
        self,
        *,
        principal: Principal,
        query: str,
        limit: int = 5,
    ) -> tuple[WikiPageSearchHit, ...]:
        AuthorizationService().require(principal, Permission.READ_DOCUMENTS)
        if type(limit) is not int or not 1 <= limit <= MAX_WIKI_SEARCH_RESULTS:
            raise WikiPageSearchInputError("The Wiki page search limit is invalid.")
        if not isinstance(query, str):
            raise WikiPageSearchInputError("The Wiki page query must be text.")
        normalized = " ".join(unicodedata.normalize("NFKC", query).split())
        if not normalized or len(normalized) > 4_096:
            raise WikiPageSearchInputError("The Wiki page query is outside its bounds.")
        terms = _query_terms(normalized)
        if not terms:
            return ()

        tenant_id = UUID(principal.tenant_id)
        try:
            await set_tenant_context(self._session, tenant_id)
            rows = await self._artifacts.search_page_artifacts(
                tenant_id=tenant_id,
                query_terms=terms,
                limit=limit,
            )
        except SQLAlchemyError as exc:
            raise WikiPageSearchDependencyError(
                "The Wiki page search index is temporarily unavailable."
            ) from exc
        return tuple(
            WikiPageSearchHit(
                artifact_id=artifact.id,
                document_version_id=artifact.document_version_id,
                title=artifact.page_title[:MAX_WIKI_TITLE_CHARS] or "Untitled page",
                summary_text=(
                    artifact.page_summary_text[:MAX_WIKI_SUMMARY_CHARS]
                    if artifact.page_summary_text
                    else None
                ),
                score=score,
                review_status=artifact.review_status,
            )
            for artifact, score in rows
        )


def _query_terms(query: str) -> tuple[str, ...]:
    return tuple(
        term
        for term in dict.fromkeys(re.findall(r"[\w]+", query.casefold()))
        if term not in _ENGLISH_QUERY_FILLER and len(term) > 1
    )


def _normalize_space(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())
