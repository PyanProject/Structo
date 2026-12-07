"""Persist generation jobs and their worker leases."""
from alembic import op
import sqlalchemy as sa


revision = "20261207_02"
down_revision = "20261207_01"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "generation_job",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("prompt", sa.String(500), nullable=False),
        sa.Column("state", sa.String(9), nullable=False, server_default="queued"),
        sa.Column("attempts", sa.SmallInteger, nullable=False, server_default="0"),
        sa.Column("lease_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("state IN ('queued', 'running', 'succeeded', 'failed')", name="generation_job_state"),
        sa.CheckConstraint("attempts BETWEEN 0 AND 3", name="generation_job_attempts"),
        sa.CheckConstraint(
            "(state = 'running') = (lease_expires_at IS NOT NULL) AND "
            "(state IN ('running', 'succeeded')) = (lease_token IS NOT NULL)",
            name="generation_job_lease",
        ),
    )
    op.create_index("ix_generation_job_owner_id", "generation_job", ["owner_id"])
    op.create_index("generation_job_queue", "generation_job", ["created_at", "id"],
                    postgresql_where=sa.text("state = 'queued'"))
    op.create_index("generation_job_single_running", "generation_job", ["state"], unique=True,
                    postgresql_where=sa.text("state = 'running'"))


def downgrade():
    op.drop_table("generation_job")
