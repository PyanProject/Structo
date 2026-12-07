"""Create the PostgreSQL CRM foundation."""
from alembic import op
import sqlalchemy as sa


revision = "20261207_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    roles = op.create_table(
        "role",
        sa.Column("name", sa.String(20), primary_key=True),
    )
    op.bulk_insert(roles, [{"name": "member"}, {"name": "admin"}])
    tariffs = op.create_table(
        "tariff",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("code", sa.String(20), nullable=False, unique=True),
    )
    op.bulk_insert(tariffs, [
        {"id": 1, "code": "free"},
        {"id": 2, "code": "pro"},
        {"id": 3, "code": "business"},
    ])
    op.create_table(
        "user",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("username", sa.String(150), unique=True, nullable=False),
        sa.Column("password", sa.String(255), nullable=False),
        sa.Column("email", sa.String(150), unique=True, nullable=False),
        sa.Column("confirmed", sa.Integer),
        sa.Column("confirmation_code", sa.Integer),
        sa.Column("display_name", sa.String(150)),
        sa.Column("role", sa.String(20), sa.ForeignKey("role.name"), nullable=False, server_default="member"),
    )
    op.create_table(
        "subscription",
        sa.Column("user_id", sa.Integer, sa.ForeignKey("user.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("tariff_id", sa.Integer, sa.ForeignKey("tariff.id"), nullable=False),
    )
    op.create_table(
        "audit_event",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("user.id", ondelete="SET NULL")),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "downloaded_file",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("user.id"), nullable=False),
        sa.Column("filename", sa.String(150), nullable=False),
        sa.Column("prompt", sa.String(500)),
        sa.Column("download_time", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "artifact_namespace",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("token", sa.String(32), nullable=False),
    )
    op.execute("INSERT INTO artifact_namespace (id, token) VALUES (1, replace(gen_random_uuid()::text, '-', ''))")


def downgrade():
    op.drop_table("artifact_namespace")
    op.drop_table("downloaded_file")
    op.drop_table("audit_event")
    op.drop_table("subscription")
    op.drop_table("user")
    op.drop_table("tariff")
    op.drop_table("role")
