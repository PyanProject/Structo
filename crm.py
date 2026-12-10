"""Administrator CRM routes. The application request guard authenticates the blueprint."""

from datetime import timedelta
from unicodedata import category
from uuid import UUID

from flask import Blueprint, abort, g, jsonify, redirect, render_template, request, url_for
from sqlalchemy import case, func, literal, null, union_all

import generation_queue as queue
from structo_db import (
    AuditEvent, CustomerNote, GenerationError, GenerationJob, Subscription, SupportTicket, Tariff, User,
    WorkerHeartbeat, db,
)


crm = Blueprint("crm", __name__, url_prefix="/admin")
ERROR_DETAILS = {
    queue.LEASE_EXPIRED: "Время захвата задачи истекло до получения результата попытки.",
    queue.WORKER_FAILED: "Воркер сообщил об ошибке генерации или проверки результата.",
}
CRM_ERROR_MESSAGES = {
    400: "Проверьте параметры запроса.",
    403: "Доступ к CRM разрешён только администраторам.",
    404: "Страница или запись не найдена.",
}
ERROR_PERIODS = {"24h": timedelta(hours=24), "7d": timedelta(days=7)}
JOB_STATES = ("queued", "running", "succeeded", "failed")
REFRESH_INTERVAL = 5
AUDIT_FIELDS = {
    "crm_tariff_assigned": {"previous_tariff_id": int, "tariff_id": int},
    "crm_note_added": {"customer_id": int},
    "crm_ticket_opened": {"customer_id": int},
    "crm_ticket_status_changed": {"customer_id": int, "previous_status": ("open", "closed"),
                                  "status": ("open", "closed")},
    "crm_job_retried": {"previous_attempts": int, "last_error": tuple(ERROR_DETAILS)},
}


@crm.errorhandler(400)
@crm.errorhandler(403)
@crm.errorhandler(404)
def crm_page_error(error):
    if request.method not in {"GET", "HEAD"}:
        # Keep the application JSON error contract for POST requests.
        return jsonify(success=False, message=error.description, error=error.description), error.code
    description = CRM_ERROR_MESSAGES[error.code]
    if error.code == 400:
        description = error.description
    return render_template("crm/error.html", description=description), error.code


def audit(action, target_type, target_id, **details):
    db.session.add(AuditEvent(
        user_id=g.user.id, action=action, target_type=target_type, target_id=str(target_id), details=details,
    ))


def form_text(field, label, limit, errors, *, multiline=False):
    value = request.form.get(field, "")
    if multiline:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
    for character in value:
        # Space separators include NBSP. Joiners support emoji and ordinary script shaping.
        if (character.isprintable() or category(character) == "Zs"
                or character in "\u200c\u200d" or (multiline and character in "\n\t")):
            continue
        errors[field] = f"Поле «{label}» содержит недопустимые управляющие символы или символы форматирования."
        break
    if field not in errors and (not value.strip() or len(value) > limit):
        errors[field] = f"Поле «{label}» должно содержать от 1 до {limit} символов."
    return value


def customer_form_error(user_id, operation, errors, *, ticket_id=None):
    if request.mimetype not in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        abort(400, description=next(iter(errors.values())))
    return render_user(user_id, operation=operation, errors=errors, ticket_id=ticket_id), 400


def visible_audit_details(event):
    if not isinstance(event.details, dict):
        return {}
    visible = {}
    for field, allowed in AUDIT_FIELDS.get(event.action, {}).items():
        value = event.details.get(field)
        if (allowed is int and type(value) is int and 0 <= value <= 2**31 - 1
                or isinstance(allowed, tuple) and value in allowed):
            visible[field] = value
        elif field in event.details and value is None:
            visible[field] = None
    return visible


def user_redirect(user_id):
    return redirect(url_for("crm.user_detail", user_id=user_id), code=303)


@crm.get("/")
@crm.get("/dashboard")
def dashboard():
    now = func.statement_timestamp()
    expired = queue.expired_lease(now)
    state = effective_job_state(now)
    finished_at = case(
        (expired & (GenerationJob.attempts >= queue.MAX_ATTEMPTS), GenerationJob.lease_expires_at),
        else_=GenerationJob.finished_at,
    )
    queue_seconds = func.extract("epoch", GenerationJob.first_started_at - GenerationJob.created_at)
    wall_seconds = func.extract("epoch", finished_at - GenerationJob.created_at)
    terminal = state.in_(("succeeded", "failed"))
    metrics = db.session.execute(db.select(
        func.count().label("total"),
        db.select(func.count(User.id)).scalar_subquery().label("user_count"),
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
                           recent=recent, stale_seconds=int(queue.LEASE.total_seconds()),
                           refresh_url=request.full_path.removesuffix("?"), refresh_interval=REFRESH_INTERVAL)


@crm.get("/audit")
def audit_journal():
    filters = {field: request.args.get(field, "").strip()
               for field in ("actor", "action", "target_type", "target_id", "period")}
    actor = filters["actor"]
    if actor and (not actor.isascii() or not actor.isdecimal() or len(actor) > 10
                  or not 1 <= int(actor) <= 2**31 - 1):
        abort(400, description="Введите корректный ID автора.")
    if filters["period"] and filters["period"] not in ERROR_PERIODS:
        abort(400, description="Выберите допустимый период.")

    query = db.select(AuditEvent, User.username).outerjoin(User, User.id == AuditEvent.user_id)
    if actor:
        query = query.where(AuditEvent.user_id == int(actor))
    for field, limit in (("action", 50), ("target_type", 30), ("target_id", 36)):
        value = filters[field]
        if value:
            if len(value) > limit or not value.isprintable():
                abort(400, description="Введите корректный фильтр действия или объекта.")
            query = query.where(getattr(AuditEvent, field) == value)
    if filters["period"]:
        query = query.where(AuditEvent.created_at >= func.statement_timestamp() - ERROR_PERIODS[filters["period"]])
    page_number = request.args.get("page", 1, type=int)
    if not 1 <= page_number <= 2**31 - 1:
        abort(404)
    per_page = 30
    rows = db.session.execute(query.order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc())
                              .offset((page_number - 1) * per_page).limit(per_page + 1)).all()
    if not rows and page_number > 1:
        abort(404)
    entries = [(event, author, visible_audit_details(event)) for event, author in rows[:per_page]]
    return render_template("crm/audit.html", entries=entries, filters=filters, actions=("admin_bootstrapped", *AUDIT_FIELDS),
                           periods=ERROR_PERIODS, page=page_number, has_next=len(rows) > per_page)


@crm.get("/errors")
def errors():
    code = request.args.get("code", "")
    period = request.args.get("period", "")
    job = request.args.get("job", "").strip()
    if (code and code not in ERROR_DETAILS) or (period and period not in ERROR_PERIODS):
        abort(400, description="Выберите допустимый тип ошибки и период.")
    try:
        job_id = UUID(job) if job else None
    except ValueError:
        abort(400, description="Введите корректный ID задачи.")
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
    return render_user(user_id)


def render_user(user_id, *, operation=None, errors=None, ticket_id=None):
    user = db.get_or_404(User, user_id)
    tariffs = db.session.scalars(db.select(Tariff).order_by(Tariff.id)).all()
    notes = db.session.scalars(db.select(CustomerNote).filter_by(customer_id=user_id)
                               .order_by(CustomerNote.id.desc())).all()
    tickets = db.session.scalars(db.select(SupportTicket).filter_by(customer_id=user_id)
                                 .order_by(SupportTicket.id.desc())).all()
    history = db.session.execute(
        db.select(GenerationJob.id, GenerationJob.created_at,
                  effective_job_state(func.statement_timestamp()).label("status"))
        .where(GenerationJob.owner_id == user_id)
        .order_by(GenerationJob.created_at.desc(), GenerationJob.id.desc()).limit(10)
    ).all()
    values = {field: request.form.get(field, "") for field in ("tariff", "subject", "body")} if errors else {}
    return render_template("crm/user.html", user=user, tariffs=tariffs, notes=notes, tickets=tickets, history=history,
                           operation=operation, errors=errors or {}, values=values, error_ticket_id=ticket_id)


@crm.post("/users/<int:user_id>/tariff")
def assign_tariff(user_id):
    code = request.form.get("tariff", "")
    tariff = None
    if 1 <= len(code) <= 20 and code.isprintable():
        tariff = db.session.scalar(db.select(Tariff).filter_by(code=code))
    if tariff is None:
        return customer_form_error(user_id, "tariff", {"tariff": "Выберите существующий тариф."})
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
    errors = {}
    body = form_text("body", "Новая заметка", 2000, errors, multiline=True)
    if errors:
        return customer_form_error(user_id, "note", errors)
    note = CustomerNote(customer_id=user_id, author_id=g.user.id, body=body)
    db.session.add(note)
    db.session.flush()
    audit("crm_note_added", "customer_note", note.id, customer_id=user_id)
    db.session.commit()
    return user_redirect(user_id)


@crm.post("/users/<int:user_id>/tickets")
def open_ticket(user_id):
    db.get_or_404(User, user_id)
    errors = {}
    subject = form_text("subject", "Тема", 150, errors)
    body = form_text("body", "Описание", 2000, errors, multiline=True)
    if errors:
        return customer_form_error(user_id, "ticket", errors)
    ticket = SupportTicket(customer_id=user_id, author_id=g.user.id, subject=subject, body=body)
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
        return customer_form_error(user_id, "status", {"status": "Выберите допустимый статус обращения."},
                                   ticket_id=ticket_id)
    if status != ticket.status:
        audit("crm_ticket_status_changed", "support_ticket", ticket.id,
              customer_id=user_id, previous_status=ticket.status, status=status)
        ticket.status = status
        db.session.commit()
    return user_redirect(user_id)


def effective_job_state(now):
    expired = queue.expired_lease(now)
    return case(
        (expired & (GenerationJob.attempts >= queue.MAX_ATTEMPTS), "failed"),
        (expired, "queued"),
        else_=GenerationJob.state,
    )


@crm.get("/jobs")
def jobs():
    now = queue.database_time()
    state = effective_job_state(now)
    status = request.args.get("status", "")
    if status and status not in JOB_STATES:
        abort(400, description="Выберите допустимый статус задачи.")
    page_number = request.args.get("page", 1, type=int)
    if not 1 <= page_number <= 2**31 - 1:
        abort(404)
    query = db.select(GenerationJob.id, GenerationJob.owner_id, GenerationJob.created_at, state.label("status"))
    if status:
        query = query.where(state == status)
    per_page = 30
    rows = db.session.execute(query.order_by(GenerationJob.created_at.desc(), GenerationJob.id.desc())
                              .offset((page_number - 1) * per_page).limit(per_page + 1)).all()
    return render_template("crm/jobs.html", jobs=rows[:per_page], page=page_number, has_next=len(rows) > per_page,
                           status=status, states=JOB_STATES, refresh_url=request.full_path.removesuffix("?"),
                           refresh_interval=REFRESH_INTERVAL)


@crm.get("/jobs/<uuid:job_id>")
def job_detail(job_id):
    return render_job(job_id, refresh=True)


def render_job(job_id, *, refresh=False, retry_error=None):
    job = db.get_or_404(GenerationJob, job_id)
    status = job.state
    now = queue.database_time() if status == "running" else None
    if now is not None and job.lease_expires_at <= now:
        status = "failed" if job.attempts >= queue.MAX_ATTEMPTS else "queued"
    expired = job.state == "running" and status != "running"
    error = queue.LEASE_EXPIRED if expired else job.last_error
    error_at = job.lease_expires_at if expired else job.last_error_at
    ended_at = None
    if status in ("succeeded", "failed"):
        ended_at = job.lease_expires_at if expired else job.finished_at
    elif status == "running":
        ended_at = now
    elapsed = (ended_at - job.first_started_at).total_seconds() if ended_at and job.first_started_at else None
    return render_template("crm/job.html", job=job, status=status, error=ERROR_DETAILS.get(error), error_at=error_at,
                           max_attempts=queue.MAX_ATTEMPTS, retry_error=retry_error, elapsed=elapsed,
                           refresh_url=request.path if refresh else None, refresh_interval=REFRESH_INTERVAL)


@crm.post("/jobs/<uuid:job_id>/retry")
def retry_job(job_id):
    queue.expire_leases(GenerationJob.id == job_id)
    job = db.get_or_404(GenerationJob, job_id, with_for_update=True)
    if job.state != "failed":
        message = "Повторить можно только задачу с ошибкой."
        if request.mimetype not in {"application/x-www-form-urlencoded", "multipart/form-data"}:
            abort(409, description=message)
        db.session.rollback()
        return render_job(job_id, retry_error=message), 409
    audit("crm_job_retried", "generation_job", job.id, previous_attempts=job.attempts, last_error=job.last_error)
    job.state = "queued"
    job.attempts = 0
    job.finished_at = None
    db.session.commit()
    return redirect(url_for("crm.job_detail", job_id=job_id), code=303)
