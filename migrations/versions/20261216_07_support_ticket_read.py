"""Persist each administrator's last read customer message."""

from alembic import op
import sqlalchemy as sa


revision = "20261216_07"
down_revision = "20261207_06"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "support_ticket_read",
        sa.Column("admin_id", sa.Integer, sa.ForeignKey("user.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("ticket_id", sa.Integer, sa.ForeignKey("support_ticket.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("message_id", sa.Integer, nullable=False),
    )


def downgrade():
    op.drop_table("support_ticket_read")
