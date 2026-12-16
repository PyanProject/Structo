import os
from datetime import datetime, timezone
from ipaddress import ip_address
from uuid import uuid4

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import exc
from sqlalchemy.engine import make_url


db = SQLAlchemy()


def postgres_url(variable="STRUCTO_DATABASE_URL"):
    message = (
        f"Set {variable} to a postgresql+psycopg URL with an explicit user, "
        "loopback host and database name. URL query options are disabled."
    )
    try:
        url = make_url(os.environ.get(variable, ""))
        host = "127.0.0.1" if url.host == "localhost" else url.host
        loopback = ip_address(host).is_loopback
    except (exc.ArgumentError, ValueError):
        raise RuntimeError(message) from None
    if url.drivername != "postgresql+psycopg" or not loopback or not url.database or not url.username or url.query:
        raise RuntimeError(message)
    if url.port is not None and not 1 <= url.port <= 65535:
        raise RuntimeError(message)
    # Explicit hostaddr also prevents inherited libpq settings from changing the destination.
    return url.set(host=host, port=url.port or 5432, query={"hostaddr": host})


class Role(db.Model):
    name = db.Column(db.String(20), primary_key=True)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    confirmed = db.Column(db.Integer, default=0)
    confirmation_code = db.Column(db.Integer, default=0)
    display_name = db.Column(db.String(150))
    role = db.Column(db.String(20), db.ForeignKey("role.name"), nullable=False, server_default="member")
    current_subscription = db.relationship("Subscription", uselist=False, cascade="all, delete-orphan",
                                           passive_deletes=True)

    @property
    def subscription(self):
        return self.current_subscription.tariff_id if self.current_subscription else 1


class Tariff(db.Model):
    id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    code = db.Column(db.String(20), unique=True, nullable=False)


class Subscription(db.Model):
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), primary_key=True)
    tariff_id = db.Column(db.Integer, db.ForeignKey("tariff.id"), nullable=False)


class AuditEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="SET NULL"))
    action = db.Column(db.String(50), nullable=False)
    target_type = db.Column(db.String(30))
    target_id = db.Column(db.String(36))
    details = db.Column(db.JSON)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, server_default=db.func.now())


class CustomerNote(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    author_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    body = db.Column(db.String(2000), nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, server_default=db.func.now())


class SupportTicket(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    author_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    author_role = db.Column(db.String(8), nullable=False, server_default="admin")
    subject = db.Column(db.String(150), nullable=False)
    body = db.Column(db.String(2000), nullable=False)
    status = db.Column(db.String(11), nullable=False, server_default="open")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, server_default=db.func.now())
    last_message_at = db.Column(db.DateTime(timezone=True), nullable=False, server_default=db.func.now())

    __table_args__ = (
        db.CheckConstraint("status IN ('open', 'in_progress', 'closed')", name="support_ticket_status"),
        db.CheckConstraint("author_role IN ('customer', 'admin')", name="support_ticket_author_role"),
        db.Index("support_ticket_activity", last_message_at, id),
        db.Index("support_ticket_status_activity", status, last_message_at, id),
        db.Index("support_ticket_customer_activity", customer_id, last_message_at, id),
    )


class SupportMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    ticket_id = db.Column(db.Integer, db.ForeignKey("support_ticket.id", ondelete="CASCADE"), nullable=False)
    author_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    author_role = db.Column(db.String(8), nullable=False)
    body = db.Column(db.String(2000), nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False)

    __table_args__ = (
        db.CheckConstraint("author_role IN ('customer', 'admin')", name="support_message_author_role"),
        db.Index("support_message_chronology", ticket_id, created_at, id),
    )


class SupportTicketRead(db.Model):
    admin_id = db.Column(db.Integer, db.ForeignKey("user.id", ondelete="CASCADE"), primary_key=True)
    ticket_id = db.Column(db.Integer, db.ForeignKey("support_ticket.id", ondelete="CASCADE"), primary_key=True)
    # Zero represents the customer-authored opening message stored on the ticket itself.
    message_id = db.Column(db.Integer, nullable=False)


class DownloadedFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    filename = db.Column(db.String(150), nullable=False)
    prompt = db.Column(db.String(500))
    download_time = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ArtifactNamespace(db.Model):
    id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    token = db.Column(db.String(32), nullable=False)


class GenerationJob(db.Model):
    id = db.Column(db.Uuid, primary_key=True, default=uuid4)
    owner_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    prompt = db.Column(db.String(500), nullable=False)
    translated_prompt = db.Column(db.String(500))
    state = db.Column(db.String(9), nullable=False, server_default="queued")
    attempts = db.Column(db.SmallInteger, nullable=False, server_default="0")
    lease_token = db.Column(db.Uuid)
    lease_expires_at = db.Column(db.DateTime(timezone=True))
    last_error = db.Column(db.String(20))
    last_error_at = db.Column(db.DateTime(timezone=True))
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, server_default=db.func.now())
    first_claim_pending = db.Column(db.Boolean, nullable=False, server_default=db.true())
    first_started_at = db.Column(db.DateTime(timezone=True))
    finished_at = db.Column(db.DateTime(timezone=True))

    __table_args__ = (
        db.CheckConstraint("state IN ('queued', 'running', 'succeeded', 'failed')", name="generation_job_state"),
        db.CheckConstraint("attempts BETWEEN 0 AND 3", name="generation_job_attempts"),
        db.CheckConstraint(
            "(state = 'running') = (lease_expires_at IS NOT NULL) AND "
            "(state IN ('running', 'succeeded')) = (lease_token IS NOT NULL)",
            name="generation_job_lease",
        ),
        db.Index("generation_job_queue", "created_at", "id", postgresql_where=db.text("state = 'queued'")),
        db.Index("generation_job_single_running", "state", unique=True,
                 postgresql_where=db.text("state = 'running'"), sqlite_where=db.text("state = 'running'")),
    )


class WorkerHeartbeat(db.Model):
    id = db.Column(db.Integer, primary_key=True, autoincrement=False)
    last_seen_at = db.Column(db.DateTime(timezone=True), nullable=False)

    __table_args__ = (db.CheckConstraint("id = 1", name="worker_heartbeat_singleton"),)


class GenerationError(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.Uuid, db.ForeignKey("generation_job.id"), nullable=False)
    code = db.Column(db.String(20), nullable=False)
    occurred_at = db.Column(db.DateTime(timezone=True), nullable=False)

    __table_args__ = (db.Index("generation_error_order", "occurred_at", "job_id", "id"),)
