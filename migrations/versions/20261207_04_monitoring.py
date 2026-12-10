"""Persist job timing, worker contact and generation errors."""

from alembic import op
import sqlalchemy as sa


revision = "20261207_04"
down_revision = "20261207_03"
branch_labels = None
depends_on = None


def upgrade():
    # Older jobs may already have been retried, even when their attempt count is zero.
    op.add_column("generation_job", sa.Column("first_claim_pending", sa.Boolean(), nullable=False,
                                              server_default=sa.false()))
    op.alter_column("generation_job", "first_claim_pending", server_default=sa.true())
    op.add_column("generation_job", sa.Column("first_started_at", sa.DateTime(timezone=True)))
    op.add_column("generation_job", sa.Column("finished_at", sa.DateTime(timezone=True)))
    op.create_table(
        "worker_heartbeat",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("id = 1", name="worker_heartbeat_singleton"),
    )
    op.create_table(
        "generation_error",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("job_id", sa.Uuid, sa.ForeignKey("generation_job.id"), nullable=False),
        sa.Column("code", sa.String(20), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("generation_error_order", "generation_error", ["occurred_at", "job_id", "id"])
    op.execute(
        "INSERT INTO generation_error (job_id, code, occurred_at) "
        "SELECT id, last_error, last_error_at FROM generation_job "
        "WHERE last_error IN ('worker_failed', 'lease_expired') AND last_error_at IS NOT NULL"
    )
    op.execute(
        "UPDATE generation_job AS job SET first_claim_pending = true "
        "WHERE state = 'queued' AND attempts = 0 "
        "AND lease_token IS NULL AND lease_expires_at IS NULL "
        "AND last_error IS NULL AND last_error_at IS NULL "
        "AND NOT EXISTS (SELECT 1 FROM audit_event AS event "
        "WHERE event.action = 'crm_job_retried' AND lower(event.target_id) = CAST(job.id AS text))"
    )


def downgrade():
    op.drop_table("generation_error")
    op.drop_table("worker_heartbeat")
    op.drop_column("generation_job", "finished_at")
    op.drop_column("generation_job", "first_started_at")
    op.drop_column("generation_job", "first_claim_pending")
