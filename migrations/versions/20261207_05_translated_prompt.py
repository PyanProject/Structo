"""Keep a local translation alongside the original generation prompt."""
from alembic import op
import sqlalchemy as sa


revision = "20261207_05"
down_revision = "20261207_04"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("generation_job", sa.Column("translated_prompt", sa.String(500)))


def downgrade():
    op.drop_column("generation_job", "translated_prompt")
