"""Extend existing support tickets with a reply history and activity timestamps."""

from alembic import op
import sqlalchemy as sa


revision = "20261207_06"
down_revision = "20261207_05"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("support_ticket", sa.Column("author_role", sa.String(8), nullable=False, server_default="admin"))
    op.create_check_constraint("support_ticket_author_role", "support_ticket", "author_role IN ('customer', 'admin')")
    op.add_column("support_ticket", sa.Column("last_message_at", sa.DateTime(timezone=True)))
    op.execute("UPDATE support_ticket SET last_message_at = created_at")
    op.alter_column("support_ticket", "last_message_at", nullable=False, server_default=sa.func.now())
    op.alter_column("support_ticket", "status", type_=sa.String(11))
    op.drop_constraint("support_ticket_status", "support_ticket", type_="check")
    op.create_check_constraint("support_ticket_status", "support_ticket", "status IN ('open', 'in_progress', 'closed')")
    op.create_index("support_ticket_activity", "support_ticket", ["last_message_at", "id"])
    op.create_index("support_ticket_status_activity", "support_ticket", ["status", "last_message_at", "id"])
    op.create_index("support_ticket_customer_activity", "support_ticket", ["customer_id", "last_message_at", "id"])
    op.create_table(
        "support_message",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("ticket_id", sa.Integer, sa.ForeignKey("support_ticket.id", ondelete="CASCADE"), nullable=False),
        sa.Column("author_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("author_role", sa.String(8), nullable=False),
        sa.Column("body", sa.String(2000), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("author_role IN ('customer', 'admin')", name="support_message_author_role"),
    )
    op.create_index("support_message_chronology", "support_message", ["ticket_id", "created_at", "id"])


def downgrade():
    # Refuse to discard conversation data, authorship, or states that the old schema cannot store.
    connection = op.get_bind()
    connection.execute(sa.text("LOCK TABLE support_ticket, support_message IN ACCESS EXCLUSIVE MODE"))
    if connection.scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM support_message) OR EXISTS "
        "(SELECT 1 FROM support_ticket WHERE status = 'in_progress' OR author_role <> 'admin')"
    )):
        raise RuntimeError("Support data cannot be represented in the prior schema; preserve the database before rollback.")
    op.drop_table("support_message")
    for index in ("support_ticket_activity", "support_ticket_status_activity", "support_ticket_customer_activity"):
        op.drop_index(index, table_name="support_ticket")
    op.drop_constraint("support_ticket_status", "support_ticket", type_="check")
    op.create_check_constraint("support_ticket_status", "support_ticket", "status IN ('open', 'closed')")
    op.alter_column("support_ticket", "status", type_=sa.String(6))
    op.drop_column("support_ticket", "last_message_at")
    op.drop_column("support_ticket", "author_role")
