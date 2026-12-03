"""Merge the fork's extraction-cache head with upstream 1.3.1's head.

Revision ID: f0a1c3e5d7b9
Revises: e4xcache1a2b, d4f8b2e6a1c9
Create Date: 2026-12-03

The fork's E3/E4 migrations (source-span filter, extraction checkpoint cache) were cut on
v1.2.3 and end at ``e4xcache1a2b``. Upstream 1.3.1 added its own three migrations on the same
parent, ending at ``d4f8b2e6a1c9``. A database already at the fork head upgrades through the
upstream branch and then this merge. A structural merge revision with no schema changes: its only
job is to unify the DAG, as ``tests/test_alembic_dag.py::test_single_head`` requires.
"""

from collections.abc import Sequence

from hindsight_api.alembic._dialect import run_for_dialect

revision: str = "f0a1c3e5d7b9"
down_revision: str | Sequence[str] | None = ("e4xcache1a2b", "d4f8b2e6a1c9")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _pg_upgrade() -> None:
    pass


def _pg_downgrade() -> None:
    pass


def _oracle_upgrade() -> None:
    pass


def _oracle_downgrade() -> None:
    pass


def upgrade() -> None:
    run_for_dialect(pg=_pg_upgrade, oracle=_oracle_upgrade)


def downgrade() -> None:
    run_for_dialect(pg=_pg_downgrade, oracle=_oracle_downgrade)
