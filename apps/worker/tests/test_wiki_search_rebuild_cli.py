"""CLI contract for the tenant-scoped Wiki projection rebuild."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from openwikirag import wiki_search_rebuild_cli
from openwikirag.application.wiki_search_rebuild import WikiPageSearchRebuildResult


def _result(*, dry_run: bool) -> WikiPageSearchRebuildResult:
    return WikiPageSearchRebuildResult(
        scanned=2,
        validated=2,
        would_rebuild=2 if dry_run else 0,
        rebuilt=0 if dry_run else 2,
        skipped=0,
        dry_run=dry_run,
    )


def test_cli_defaults_to_dry_run_and_requires_one_tenant(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tenant_id = uuid4()
    calls: list[tuple[UUID, int, bool]] = []

    async def fake_run(
        *,
        tenant_id: UUID,
        limit: int,
        dry_run: bool,
    ) -> WikiPageSearchRebuildResult:
        calls.append((tenant_id, limit, dry_run))
        return _result(dry_run=dry_run)

    monkeypatch.setattr(wiki_search_rebuild_cli, "run", fake_run)
    exit_code = wiki_search_rebuild_cli.main(["--tenant", str(tenant_id), "--limit", "2"])

    assert exit_code == 0
    assert calls == [(tenant_id, 2, True)]
    assert capsys.readouterr().out.startswith("Dry run: scanned=2, validated=2")


def test_cli_requires_explicit_apply_for_persistent_updates(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tenant_id = uuid4()
    calls: list[bool] = []

    async def fake_run(
        *,
        tenant_id: UUID,
        limit: int,
        dry_run: bool,
    ) -> WikiPageSearchRebuildResult:
        del tenant_id, limit
        calls.append(dry_run)
        return _result(dry_run=dry_run)

    monkeypatch.setattr(wiki_search_rebuild_cli, "run", fake_run)
    exit_code = wiki_search_rebuild_cli.main(["--tenant", str(tenant_id), "--apply"])

    assert exit_code == 0
    assert calls == [False]
    assert capsys.readouterr().out.startswith("Applied: scanned=2, validated=2")


def test_cli_does_not_print_database_exception_details(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fail_run(
        *,
        tenant_id: UUID,
        limit: int,
        dry_run: bool,
    ) -> WikiPageSearchRebuildResult:
        del tenant_id, limit, dry_run
        raise SQLAlchemyError("private database connection details")

    monkeypatch.setattr(wiki_search_rebuild_cli, "run", fail_run)
    exit_code = wiki_search_rebuild_cli.main(["--tenant", str(uuid4())])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "database operation failed" in captured.err
    assert "private database connection details" not in captured.err
