"""Add a rebuildable full-text projection for Wiki pages."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019_wiki_search_index"
down_revision: str | None = "0018_private_data_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "wiki_page_artifacts",
        sa.Column(
            "page_title",
            sa.Text(),
            nullable=False,
            server_default=sa.text("''"),
        ),
    )
    op.add_column(
        "wiki_page_artifacts",
        sa.Column(
            "page_search_text",
            sa.Text(),
            nullable=False,
            server_default=sa.text("''"),
        ),
    )
    op.add_column(
        "wiki_page_artifacts",
        sa.Column("page_summary_text", sa.Text(), nullable=True),
    )
    op.execute(
        """
        CREATE INDEX ix_wiki_page_artifacts_search
        ON wiki_page_artifacts USING GIN (
            (
                setweight(to_tsvector('simple', page_title), 'A') ||
                setweight(to_tsvector('simple', page_search_text), 'B')
            )
        )
        WHERE page_search_text <> ''
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_wiki_page_artifacts_search")
    op.drop_column("wiki_page_artifacts", "page_summary_text")
    op.drop_column("wiki_page_artifacts", "page_search_text")
    op.drop_column("wiki_page_artifacts", "page_title")
