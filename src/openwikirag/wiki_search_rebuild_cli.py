"""Rebuild one tenant's Wiki search projection: python -m openwikirag.wiki_search_rebuild_cli."""

import argparse
import asyncio
import sys
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from openwikirag.application.wiki_page_artifacts import WikiPageArtifactError
from openwikirag.application.wiki_search_rebuild import (
    MAX_WIKI_SEARCH_REBUILD_BATCH,
    WikiPageSearchRebuildInputError,
    WikiPageSearchRebuildResult,
    WikiPageSearchRebuildService,
)
from openwikirag.core.config import get_settings
from openwikirag.infrastructure.database import create_database_engine, create_session_factory
from openwikirag.infrastructure.storage import build_object_storage


async def run(
    *,
    tenant_id: UUID,
    limit: int,
    dry_run: bool,
) -> WikiPageSearchRebuildResult:
    """Run a bounded dry-run or apply operation for exactly one tenant."""

    settings = get_settings()
    engine = create_database_engine(settings.database_url)
    storage = build_object_storage(settings)
    try:
        async with create_session_factory(engine)() as session:
            service = WikiPageSearchRebuildService(session, storage)
            return await service.rebuild(
                tenant_id=tenant_id,
                limit=limit,
                dry_run=dry_run,
            )
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", type=UUID, required=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=MAX_WIKI_SEARCH_REBUILD_BATCH,
        help=f"Maximum page artifacts to inspect (1-{MAX_WIKI_SEARCH_REBUILD_BATCH}).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Persist projections. Without this flag, validate and report only.",
    )
    args = parser.parse_args(argv)

    try:
        result = asyncio.run(
            run(
                tenant_id=args.tenant,
                limit=args.limit,
                dry_run=not args.apply,
            )
        )
    except WikiPageSearchRebuildInputError as exc:
        parser.error(str(exc))
    except WikiPageArtifactError:
        print(
            "Wiki search rebuild stopped: a page object could not be safely read or validated.",
            file=sys.stderr,
        )
        return 1
    except SQLAlchemyError:
        print("Wiki search rebuild stopped: a database operation failed.", file=sys.stderr)
        return 1

    action = "Dry run" if result.dry_run else "Applied"
    print(
        f"{action}: scanned={result.scanned}, validated={result.validated}, "
        f"would_rebuild={result.would_rebuild}, rebuilt={result.rebuilt}, "
        f"skipped={result.skipped}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
