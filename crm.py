"""Administrator CRM routes. The application request guard authenticates the blueprint."""

from datetime import timedelta
from uuid import UUID

from flask import Blueprint, abort, g, redirect, render_template, request, url_for
from sqlalchemy import case, func, literal, null, union_all

import generation_queue as queue
from structo_db import (
    AuditEvent, CustomerNote, GenerationError, GenerationJob, Subscription, SupportTicket, Tariff, User,
    WorkerHeartbeat, db,
)


crm = Blueprint("crm", __name__, url_prefix="/admin")
ERROR_DETAILS = {
    queue.LEASE_EXPIRED: "The worker lease expired before the attempt reported a result.",
    queue.WORKER_FAILED: "The worker reported a generation or result validation failure.",
}
ERROR_PERIODS = {"24h": timedelta(hours=24), "7d": timedelta(days=7)}
JOB_STATES = ("queued", "running", "succeeded", "failed")


def audit(action, target_type, target_id, **details):
    db.session.add(AuditEvent(
        user_id=g.user.id, action=action, target_type=target_type, target_id=str(target_id), details=details,
    ))


def form_text(field, label, limit, *, multiline=False):
    value = request.form.get(field, "").strip()
    if multiline:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
    if not 1 <= len(value) <= limit or any(
        not character.isprintable() and not (multiline and character in "\n\t") for character in value
    ):
        abort(400, description=f"Enter {label} using 1 to {limit} printable characters.")
    return value


def user_redirect(user_id):
    return redirect(url_for("crm.user_detail", user_id=user_id), code=303)


@crm.get("/")
@crm.get("/dashboard")
def dashboard():
    now = func.statement_timestamp()
    expired = queue.expired_lease(now)
    state = case(
        (expired & (GenerationJob.attempts >= queue.MAX_ATTEMPTS), "failed"),
        (expired, "queued"),
        else_=GenerationJob.state,
    )
    finished_at = case(
        (expired & (GenerationJob.attempts >= queue.MAX_ATTEMPTS), GenerationJob.lease_expires_at),
        else_=GenerationJob.finished_at,
    )
    queue_seconds = func.extract("epoch", GenerationJob.first_started_at - GenerationJob.created_at)
    wall_seconds = func.extract("epoch", finished_at - GenerationJob.created_at)
    terminal = state.in_(("succeeded", "failed"))
    metrics = db.session.execute(db.select(
        func.count().label("total"),
        *(func.count().filter(state == value).label(value) for value in JOB_STATES),
        func.avg(queue_seconds).label("queue_seconds"),
        func.count(queue_seconds).label("queue_samples"),
        func.avg(wall_seconds).filter(terminal).label("wall_seconds"),
        func.count(wall_seconds).filter(terminal).label("wall_samples"),
        db.select(WorkerHeartbeat.last_seen_at).where(WorkerHeartbeat.id == 1).scalar_subquery().label("last_seen"),
        now.label("as_of"),
    ).select_from(GenerationJob)).one()
    completed = metrics.succeeded + metrics.failed
    success_rate = 100 * metrics.succeeded / completed if completed else None
    recent = metrics.last_seen is not None and metrics.as_of - metrics.last_seen < queue.LEASE
    return render_template("crm/dashboard.html", metrics=metrics, success_rate=success_rate,
                           recent=recent, stale_seconds=int(queue.LEASE.total_seconds()))


@crm.get("/errors")
def errors():
    code = request.args.get("code", "")
    period = request.args.get("period", "")
    job = request.args.get("job", "").strip()
    if (code and code not in ERROR_DETAILS) or (period and period not in ERROR_PERIODS):
        abort(400, description="Select a valid error type and time range.")
    try:
        job_id = UUID(job) if job else None
    except ValueError:
        abort(400, description="Enter a valid job ID.")
    page = request.args.get("page", 1, type=int)
    if not 1 <= page <= 2**31 - 1:
        abort(404)

    now = func.statement_timestamp()
    # Show elapsed leases even when no worker is polling. Reaping them replaces
    # this row with a persisted event in the same transaction as the job update.
    entries = union_all(
        db.select(GenerationError.id, GenerationError.job_id, GenerationError.code, GenerationError.occurred_at),
        db.select(null(), GenerationJob.id, literal(queue.LEASE_EXPIRED), GenerationJob.lease_expires_at)
        .where(queue.expired_lease(now)),
    ).subquery()
    query = db.select(entries.c.job_id, entries.c.code, entries.c.occurred_at)
    if code:
        query = query.where(entries.c.code == code)
    if period:
        query = query.where(entries.c.occurred_at >= now - ERROR_PERIODS[period])
    if job_id is not None:
        query = query.where(entries.c.job_id == job_id)
    per_page = 30
    rows = db.session.execute(query.order_by(
        entries.c.occurred_at.desc(), entries.c.job_id.desc(), entries.c.id.desc(),
    ).offset((page - 1) * per_page).limit(per_page + 1)).all()
    if not rows and page > 1:
        abort(404)
    return render_template("crm/errors.html", entries=rows[:per_page], details=ERROR_DETAILS,
                           filters={"code": code, "period": period, "job": str(job_id) if job_id else ""},
                           page=page, has_next=len(rows) > per_page)


@crm.get("/users")
def users():
    page = db.paginate(db.select(User).order_by(User.id), per_page=30)
    return render_template("crm/users.html", page=page)


@crm.get("/users/<int:user_id>")
def user_detail(user_id):
    user = db.get_or_404(User, user_id)
    tariffs = db.session.scalars(db.select(Tariff).order_by(Tariff.id)).all()
    notes = db.session.scalars(db.select(CustomerNote).filter_by(customer_id=user_id)
                               .order_by(CustomerNote.id.desc())).all()
    tickets = db.session.scalars(db.select(SupportTicket).filter_by(customer_id=user_id)
                                 .order_by(SupportTicket.id.desc())).all()
    return render_template("crm/user.html", user=user, tariffs=tariffs, notes=notes, tickets=tickets)


@crm.post("/users/<int:user_id>/tariff")
def assign_tariff(user_id):
    code = request.form.get("tariff", "")
    if not 1 <= len(code) <= 20 or not code.isprintable():
        abort(400, description="Select an existing tariff.")
    tariff = db.session.scalar(db.select(Tariff).filter_by(code=code))
    if tariff is None:
        abort(400, description="Select an existing tariff.")
    user = db.get_or_404(User, user_id, with_for_update=True)
    subscription = user.current_subscription
    if subscription is None or subscription.tariff_id != tariff.id:
        previous = user.subscription
        if subscription is None:
            user.current_subscription = Subscription(tariff_id=tariff.id)
        else:
            subscription.tariff_id = tariff.id
        audit("crm_tariff_assigned", "user", user_id, previous_tariff_id=previous, tariff_id=tariff.id)
        db.session.commit()
    return user_redirect(user_id)


@crm.post("/users/<int:user_id>/notes")
def add_note(user_id):
    db.get_or_404(User, user_id)
    note = CustomerNote(customer_id=user_id, author_id=g.user.id, body=form_text("body", "a note", 2000, multiline=True))
    db.session.add(note)
    db.session.flush()
    audit("crm_note_added", "customer_note", note.id, customer_id=user_id)
    db.session.commit()
    return user_redirect(user_id)


@crm.post("/users/<int:user_id>/tickets")
def open_ticket(user_id):
    db.get_or_404(User, user_id)
    ticket = SupportTicket(customer_id=user_id, author_id=g.user.id,
                           subject=form_text("subject", "a subject", 150),
                           body=form_text("body", "a description", 2000, multiline=True))
    db.session.add(ticket)
    db.session.flush()
    audit("crm_ticket_opened", "support_ticket", ticket.id, customer_id=user_id)
    db.session.commit()
    return user_redirect(user_id)


@crm.post("/users/<int:user_id>/tickets/<int:ticket_id>/status")
def change_ticket_status(user_id, ticket_id):
    ticket = db.session.scalar(db.select(SupportTicket).filter_by(id=ticket_id, customer_id=user_id).with_for_update())
    if ticket is None:
        abort(404)
    status = request.form.get("status")
    if status not in {"open", "closed"}:
        abort(400, description="Select a valid ticket status.")
    if status != ticket.status:
        audit("crm_ticket_status_changed", "support_ticket", ticket.id,
              customer_id=user_id, previous_status=ticket.status, status=status)
        ticket.status = status
        db.session.commit()
    return user_redirect(user_id)


def job_status(job, now):
    if job.state == "running" and job.lease_expires_at <= now:
        return "failed" if job.attempts >= queue.MAX_ATTEMPTS else "queued"
    return job.state


@crm.get("/jobs")
def jobs():
    page = db.paginate(db.select(GenerationJob).order_by(GenerationJob.created_at.desc(), GenerationJob.id.desc()),
                       per_page=30)
    now = queue.database_time()
    return render_template("crm/jobs.html", page=page, statuses={job.id: job_status(job, now) for job in page.items})


@crm.get("/jobs/<uuid:job_id>")
def job_detail(job_id):
    job = db.get_or_404(GenerationJob, job_id)
    status = job_status(job, queue.database_time())
    expired = job.state == "running" and status != "running"
    error = queue.LEASE_EXPIRED if expired else job.last_error
    error_at = job.lease_expires_at if expired else job.last_error_at
    return render_template("crm/job.html", job=job, status=status, error=ERROR_DETAILS.get(error), error_at=error_at,
                           max_attempts=queue.MAX_ATTEMPTS)


@crm.post("/jobs/<uuid:job_id>/retry")
def retry_job(job_id):
    queue.expire_leases(GenerationJob.id == job_id)
    job = db.get_or_404(GenerationJob, job_id, with_for_update=True)
    if job.state != "failed":
        abort(409, description="Only failed jobs can be retried.")
    audit("crm_job_retried", "generation_job", job.id, previous_attempts=job.attempts, last_error=job.last_error)
    job.state = "queued"
    job.attempts = 0
    job.finished_at = None
    db.session.commit()
    return redirect(url_for("crm.job_detail", job_id=job_id), code=303)
