"""Persist customer notes, support tickets and CRM audit and error details."""

from alembic import op
import sqlalchemy as sa


revision = "20261207_03"
down_revision = "20261207_02"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("audit_event", sa.Column("target_type", sa.String(30)))
    op.add_column("audit_event", sa.Column("target_id", sa.String(36)))
    op.add_column("audit_event", sa.Column("details", sa.JSON()))
    op.add_column("generation_job", sa.Column("last_error", sa.String(20)))
    op.add_column("generation_job", sa.Column("last_error_at", sa.DateTime(timezone=True)))
    op.create_table(
        "customer_note",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("customer_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("author_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("body", sa.String(2000), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_customer_note_customer_id", "customer_note", ["customer_id"])
    op.create_table(
        "support_ticket",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("customer_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("author_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("subject", sa.String(150), nullable=False),
        sa.Column("body", sa.String(2000), nullable=False),
        sa.Column("status", sa.String(6), nullable=False, server_default="open"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("status IN ('open', 'closed')", name="support_ticket_status"),
    )
    op.create_index("ix_support_ticket_customer_id", "support_ticket", ["customer_id"])


def downgrade():
    op.drop_table("support_ticket")
    op.drop_table("customer_note")
    op.drop_column("generation_job", "last_error_at")
    op.drop_column("generation_job", "last_error")
    op.drop_column("audit_event", "details")
    op.drop_column("audit_event", "target_id")
    op.drop_column("audit_event", "target_type")
