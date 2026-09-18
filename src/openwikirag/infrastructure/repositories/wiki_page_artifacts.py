"""Tenant-scoped persistence primitives for self-contained WikiRAG pages."""

import re
from typing import Any, cast
from uuid import UUID

from sqlalchemy import func, literal_column, select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import WikiGenerationArtifact, WikiPageArtifact


class WikiPageArtifactRepository:
    """Read and create page-artifact metadata in caller-owned transactions."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        *,
        tenant_id: UUID,
        artifact_id: UUID,
    ) -> WikiPageArtifact | None:
        """Load one page artifact only inside the requested tenant scope."""

        return cast(
            WikiPageArtifact | None,
            await self._session.scalar(
                select(WikiPageArtifact).where(
                    WikiPageArtifact.id == artifact_id,
                    WikiPageArtifact.tenant_id == tenant_id,
                )
            ),
        )

    async def list_page_artifacts(
        self,
        *,
        tenant_id: UUID,
        review_status: str | None,
        limit: int,
        offset: int,
    ) -> list[WikiPageArtifact]:
        """List page metadata inside one tenant and optional review state."""

        statement = select(WikiPageArtifact).where(
            WikiPageArtifact.tenant_id == tenant_id
        )
        if review_status is not None:
            statement = statement.where(WikiPageArtifact.review_status == review_status)
        statement = (
            statement.order_by(
                WikiPageArtifact.created_at.desc(),
                WikiPageArtifact.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.scalars(statement)
        return list(result.all())

    async def list_unindexed_page_artifacts(
        self,
        *,
        tenant_id: UUID,
        limit: int,
    ) -> list[WikiPageArtifact]:
        """List the oldest tenant-local page rows missing their search projection."""

        result = await self._session.scalars(
            select(WikiPageArtifact)
            .where(
                WikiPageArtifact.tenant_id == tenant_id,
                WikiPageArtifact.page_search_text == "",
            )
            .order_by(WikiPageArtifact.created_at.asc(), WikiPageArtifact.id.asc())
            .limit(limit)
        )
        return list(result.all())

    async def search_page_artifacts(
        self,
        *,
        tenant_id: UUID,
        query_terms: tuple[str, ...],
        limit: int,
    ) -> list[tuple[WikiPageArtifact, float]]:
        """Return tenant-local full-text matches, with a deterministic SQLite test path."""

        if not query_terms:
            return []

        bind = self._session.bind
        if bind is not None and bind.dialect.name == "postgresql":
            search_vector = func.setweight(
                func.to_tsvector(
                    literal_column("'simple'::regconfig"), WikiPageArtifact.page_title
                ),
                literal_column("'A'"),
            ).op("||")(
                func.setweight(
                    func.to_tsvector(
                        literal_column("'simple'::regconfig"),
                        WikiPageArtifact.page_search_text,
                    ),
                    literal_column("'B'"),
                )
            )
            query_vector = func.plainto_tsquery(
                literal_column("'simple'::regconfig"), " ".join(query_terms)
            )
            rank = func.ts_rank_cd(search_vector, query_vector)
            statement = (
                select(WikiPageArtifact, rank.label("rank"))
                .where(
                    WikiPageArtifact.tenant_id == tenant_id,
                    WikiPageArtifact.page_search_text != "",
                    search_vector.bool_op("@@")(query_vector),
                )
                .order_by(
                    rank.desc(),
                    WikiPageArtifact.created_at.desc(),
                    WikiPageArtifact.id.desc(),
                )
                .limit(limit)
            )
            rows = await self._session.execute(statement)
            return [
                (cast(WikiPageArtifact, row[0]), float(row[1])) for row in rows.all()
            ]

        # SQLite is used for isolated application tests and does not implement
        # PostgreSQL tsvector/GIN. Keep that fallback bounded and deterministic;
        # production PostgreSQL uses the indexed query above.
        statement = (
            select(WikiPageArtifact)
            .where(
                WikiPageArtifact.tenant_id == tenant_id,
                WikiPageArtifact.page_search_text != "",
            )
            .order_by(WikiPageArtifact.created_at.desc(), WikiPageArtifact.id.desc())
            .limit(10_000)
        )
        scalar_rows = await self._session.scalars(statement)
        query = set(query_terms)
        ranked: list[tuple[WikiPageArtifact, float]] = []
        for artifact in scalar_rows.all():
            title_terms = set(re.findall(r"[\w]+", artifact.page_title.casefold()))
            body_terms = set(re.findall(r"[\w]+", artifact.page_search_text.casefold()))
            matched = 4 * len(query & title_terms) + len(query & body_terms)
            if matched:
                ranked.append((artifact, matched / len(query)))
        ranked.sort(
            key=lambda item: (
                item[1],
                item[0].created_at,
                str(item[0].id),
            ),
            reverse=True,
        )
        return ranked[:limit]

    async def get_generation_artifact(
        self,
        *,
        tenant_id: UUID,
        document_version_id: UUID,
        normalized_artifact_id: UUID,
        generation_artifact_id: UUID,
    ) -> WikiGenerationArtifact | None:
        """Load generation metadata only inside its full tenant lineage."""

        return cast(
            WikiGenerationArtifact | None,
            await self._session.scalar(
                select(WikiGenerationArtifact).where(
                    WikiGenerationArtifact.id == generation_artifact_id,
                    WikiGenerationArtifact.tenant_id == tenant_id,
                    WikiGenerationArtifact.document_version_id == document_version_id,
                    WikiGenerationArtifact.normalized_artifact_id == normalized_artifact_id,
                )
            ),
        )

    async def get_by_identity(
        self,
        *,
        tenant_id: UUID,
        document_version_id: UUID,
        normalized_artifact_id: UUID,
        generation_artifact_id: UUID,
        page_checksum: str,
    ) -> WikiPageArtifact | None:
        """Find one page package only when all identity and tenant fields match."""

        return cast(
            WikiPageArtifact | None,
            await self._session.scalar(
                select(WikiPageArtifact).where(
                    WikiPageArtifact.tenant_id == tenant_id,
                    WikiPageArtifact.document_version_id == document_version_id,
                    WikiPageArtifact.normalized_artifact_id == normalized_artifact_id,
                    WikiPageArtifact.generation_artifact_id == generation_artifact_id,
                    WikiPageArtifact.page_checksum == page_checksum,
                )
            ),
        )

    async def create(
        self,
        *,
        tenant_id: UUID,
        document_version_id: UUID,
        normalized_artifact_id: UUID,
        generation_artifact_id: UUID,
        page_checksum: str,
        generation_result_checksum_sha256: str,
        content_checksum_sha256: str,
        page_title: str,
        page_search_text: str,
        page_summary_text: str | None,
        artifact_object_key: str,
        review_status: str = "draft",
    ) -> WikiPageArtifact:
        """Stage one immutable page-artifact metadata row for the outer transaction."""

        artifact = WikiPageArtifact(
            tenant_id=tenant_id,
            document_version_id=document_version_id,
            normalized_artifact_id=normalized_artifact_id,
            generation_artifact_id=generation_artifact_id,
            page_checksum=page_checksum,
            generation_result_checksum_sha256=generation_result_checksum_sha256,
            content_checksum_sha256=content_checksum_sha256,
            page_title=page_title,
            page_search_text=page_search_text,
            page_summary_text=page_summary_text,
            artifact_object_key=artifact_object_key,
            review_status=review_status,
        )
        self._session.add(artifact)
        await self._session.flush()
        return artifact

    async def compare_and_set_review_status(
        self,
        *,
        tenant_id: UUID,
        artifact_id: UUID,
        expected_status: str,
        new_status: str,
    ) -> bool:
        """Update review metadata only when the caller's state is still current."""

        result = cast(
            CursorResult[Any],
            await self._session.execute(
                update(WikiPageArtifact)
                .where(
                    WikiPageArtifact.id == artifact_id,
                    WikiPageArtifact.tenant_id == tenant_id,
                    WikiPageArtifact.review_status == expected_status,
                )
                .values(review_status=new_status)
            ),
        )
        return result.rowcount == 1

    async def update_search_projection_if_empty(
        self,
        *,
        tenant_id: UUID,
        artifact_id: UUID,
        page_title: str,
        page_search_text: str,
        page_summary_text: str | None,
    ) -> bool:
        """Populate derived search fields only while the row remains unindexed."""

        result = cast(
            CursorResult[Any],
            await self._session.execute(
                update(WikiPageArtifact)
                .where(
                    WikiPageArtifact.id == artifact_id,
                    WikiPageArtifact.tenant_id == tenant_id,
                    WikiPageArtifact.page_search_text == "",
                )
                .values(
                    page_title=page_title,
                    page_search_text=page_search_text,
                    page_summary_text=page_summary_text,
                )
            ),
        )
        return result.rowcount == 1
