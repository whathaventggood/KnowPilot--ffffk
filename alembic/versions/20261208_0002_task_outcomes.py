"""Store task due dates, run idempotency keys, and task outcomes."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "20261208_0002"
down_revision = "20261201_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tasks", sa.Column("due_on", sa.Date()))
    op.add_column("agent_runs", sa.Column("intent", sa.String(16)))
    op.add_column("agent_runs", sa.Column("request_id", sa.String(36)))
    op.add_column("agent_runs", sa.Column("request_fingerprint", sa.String(64)))
    op.add_column("agent_runs", sa.Column("task_outcome", JSONB()))
    op.create_unique_constraint(
        "uq_agent_runs_request", "agent_runs", ["conversation_id", "request_id"]
    )


def downgrade() -> None:
    op.drop_constraint("uq_agent_runs_request", "agent_runs", type_="unique")
    op.drop_column("agent_runs", "task_outcome")
    op.drop_column("agent_runs", "request_fingerprint")
    op.drop_column("agent_runs", "request_id")
    op.drop_column("agent_runs", "intent")
    op.drop_column("tasks", "due_on")
