"""Rebuild tenant-scoped Wiki search fields from immutable page packages."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from openwikirag.application.wiki_page_artifacts import (
    WikiPageArtifactIntegrityError,
    WikiPageArtifactReadService,
)
from openwikirag.application.wiki_search import build_wiki_search_projection
from openwikirag.infrastructure.database import set_tenant_context
from openwikirag.infrastructure.repositories.wiki_page_artifacts import (
    WikiPageArtifactRepository,
)
from openwikirag.infrastructure.storage import ObjectStorage
from openwikirag.security.authorization import Principal, Role

MAX_WIKI_SEARCH_REBUILD_BATCH = 100


class WikiPageSearchRebuildInputError(ValueError):
    """Raised when rebuild scope or batch controls are invalid."""


@dataclass(frozen=True, slots=True)
class WikiPageSearchRebuildResult:
    """Counts from one bounded rebuild or dry-run invocation."""

    scanned: int
    validated: int
    would_rebuild: int
    rebuilt: int
    skipped: int
    dry_run: bool


class WikiPageSearchRebuildService:
    """Backfill derived page search columns without mutating canonical objects."""

    def __init__(self, session: AsyncSession, storage: ObjectStorage) -> None:
        self._session = session
        self._storage = storage
        self._artifacts = WikiPageArtifactRepository(session)
        self._reader = WikiPageArtifactReadService(session, storage)

    async def rebuild(
        self,
        *,
        tenant_id: UUID,
        limit: int = MAX_WIKI_SEARCH_REBUILD_BATCH,
        dry_run: bool = True,
    ) -> WikiPageSearchRebuildResult:
        """Validate and optionally index at most ``limit`` legacy page rows."""

        if not isinstance(tenant_id, UUID):
            raise WikiPageSearchRebuildInputError("A tenant UUID is required.")
        if type(limit) is not int or not 1 <= limit <= MAX_WIKI_SEARCH_REBUILD_BATCH:
            raise WikiPageSearchRebuildInputError(
                f"The batch limit must be between 1 and {MAX_WIKI_SEARCH_REBUILD_BATCH}."
            )
        if type(dry_run) is not bool:
            raise WikiPageSearchRebuildInputError("Dry-run mode must be a boolean.")

        await set_tenant_context(self._session, tenant_id)
        candidates = await self._artifacts.list_unindexed_page_artifacts(
            tenant_id=tenant_id,
            limit=limit,
        )
        artifact_ids = tuple(artifact.id for artifact in candidates)
        await self._session.rollback()

        principal = Principal(
            subject_id="wiki-search-projection-rebuild",
            tenant_id=str(tenant_id),
            role=Role.OPERATOR,
        )
        validated = 0
        would_rebuild = 0
        rebuilt = 0
        skipped = 0

        for artifact_id in artifact_ids:
            try:
                await set_tenant_context(self._session, tenant_id)
                artifact = await self._reader.get(
                    principal=principal,
                    artifact_id=artifact_id,
                )
                if artifact is None:
                    await self._session.rollback()
                    skipped += 1
                    continue
                if artifact.tenant_id != tenant_id:
                    raise WikiPageArtifactIntegrityError(
                        "The page artifact belongs to a different tenant."
                    )

                projection = build_wiki_search_projection(
                    page=artifact.package.page,
                    generation=artifact.package.generation,
                )
                if not projection.title or not projection.search_text:
                    raise WikiPageArtifactIntegrityError(
                        "The page artifact does not contain searchable text."
                    )
                validated += 1

                if dry_run:
                    would_rebuild += 1
                    await self._session.rollback()
                    continue

                updated = await self._artifacts.update_search_projection_if_empty(
                    tenant_id=tenant_id,
                    artifact_id=artifact_id,
                    page_title=projection.title,
                    page_search_text=projection.search_text,
                    page_summary_text=projection.summary_text,
                )
                if updated:
                    await self._session.commit()
                    rebuilt += 1
                else:
                    await self._session.rollback()
                    skipped += 1
            except BaseException:
                await self._session.rollback()
                raise

        return WikiPageSearchRebuildResult(
            scanned=len(artifact_ids),
            validated=validated,
            would_rebuild=would_rebuild,
            rebuilt=rebuilt,
            skipped=skipped,
            dry_run=dry_run,
        )
