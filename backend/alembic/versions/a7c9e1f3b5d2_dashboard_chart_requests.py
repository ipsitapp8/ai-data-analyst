"""dashboards.chart_requests_json (charts the question asked for by name, and what became of each)

Purely additive: one nullable column. Readers treat NULL as "the question named no chart".

Revision ID: a7c9e1f3b5d2
Revises: f4b6d8a0c2e3
Create Date: 2026-12-03 16:00:00
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a7c9e1f3b5d2"
down_revision: Union[str, Sequence[str], None] = "f4b6d8a0c2e3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("dashboards", sa.Column("chart_requests_json",
                                          sa.JSON().with_variant(postgresql.JSONB(), "postgresql"), nullable=True))


def downgrade() -> None:
    op.drop_column("dashboards", "chart_requests_json")
