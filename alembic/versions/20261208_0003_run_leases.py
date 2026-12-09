"""Add run leases, heartbeats, and the interrupted terminal state."""

import sqlalchemy as sa

from alembic import op

revision = "20261208_0003"
down_revision = "20261208_0002"
branch_labels = None
depends_on = None

RUN_STATUSES = "'running', 'completed', 'failed', 'max_steps', 'interrupted'"
OLD_STATUSES = "'running', 'completed', 'failed', 'max_steps'"


def upgrade() -> None:
    op.add_column("agent_runs", sa.Column("lease_owner", sa.String(64)))
    op.add_column("agent_runs", sa.Column("lease_expires_at", sa.DateTime(timezone=True)))
    op.add_column("agent_runs", sa.Column("heartbeat_at", sa.DateTime(timezone=True)))
    op.create_index(
        "ix_agent_runs_status_lease",
        "agent_runs",
        ["status", "lease_expires_at"],
        unique=False,
    )
    op.drop_constraint(op.f("ck_agent_runs_status"), "agent_runs", type_="check")
    op.create_check_constraint(
        op.f("ck_agent_runs_status"), "agent_runs", f"status IN ({RUN_STATUSES})"
    )


def downgrade() -> None:
    # 旧状态机没有 interrupted，降级前先把中断记录归入 failed。
    op.execute("UPDATE agent_runs SET status = 'failed' WHERE status = 'interrupted'")
    op.drop_constraint(op.f("ck_agent_runs_status"), "agent_runs", type_="check")
    op.create_check_constraint(
        op.f("ck_agent_runs_status"), "agent_runs", f"status IN ({OLD_STATUSES})"
    )
    op.drop_index("ix_agent_runs_status_lease", table_name="agent_runs")
    op.drop_column("agent_runs", "heartbeat_at")
    op.drop_column("agent_runs", "lease_expires_at")
    op.drop_column("agent_runs", "lease_owner")
