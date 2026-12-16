"""Administrator CRM routes. The application request guard authenticates the blueprint."""

from uuid import UUID

from flask import Blueprint, abort, g, jsonify, redirect, render_template, request, url_for
from sqlalchemy import case, func, literal, literal_column, null, union_all
from sqlalchemy.dialects.postgresql import insert

import generation_queue as queue
from structo_db import (
    AuditEvent, CustomerNote, GenerationError, GenerationJob, Subscription, SupportMessage, SupportTicket,
    SupportTicketRead, Tariff, User, WorkerHeartbeat, db,
)
from support import (TICKET_STATES, TICKET_TRANSITIONS, add_reply, check_fields, form_text, get_ticket,
                     reply_fields, thread, ticket_fields)


crm = Blueprint("crm", __name__, url_prefix="/admin")
ERROR_DETAILS = {
    queue.LEASE_EXPIRED: "Время захвата задачи истекло до получения результата попытки.",
    queue.WORKER_FAILED: "Воркер сообщил об ошибке генерации или проверки результата.",
    queue.ARTIFACT_TOO_LARGE: "Размер OBJ превысил 64 МиБ. Файл не опубликован. Автоматический повтор для этой причины отключён.",
}
CRM_ERROR_MESSAGES = {
    400: "Проверьте параметры запроса.",
    403: "Доступ к CRM разрешён только администраторам.",
    404: "Страница или запись не найдена.",
}
# PostgreSQL calendar days can last 23 or 25 hours across a clock change.
ERROR_PERIODS = {"24h": literal_column("INTERVAL '24 hours'"), "7d": literal_column("INTERVAL '168 hours'")}
JOB_STATES = ("queued", "running", "succeeded", "failed")
REFRESH_INTERVAL = 5
AUDIT_FIELDS = {
    "crm_tariff_assigned": {"previous_tariff_id": int, "tariff_id": int},
    "crm_note_added": {"customer_id": int},
    "crm_ticket_opened": {"customer_id": int},
    "crm_ticket_status_changed": {"customer_id": int, "previous_status": TICKET_STATES, "status": TICKET_STATES},
    "crm_ticket_replied": {"customer_id": int},
    "crm_job_retried": {"previous_attempts": int, "last_error": tuple(ERROR_DETAILS)},
}


@crm.context_processor
def crm_refresh_settings():
    return {"crm_refresh_interval": REFRESH_INTERVAL}


@crm.errorhandler(400)
@crm.errorhandler(403)
@crm.errorhandler(404)
def crm_page_error(error):
    if request.method not in {"GET", "HEAD"}:
        # Keep the application JSON error contract for POST requests.
        return jsonify(success=False, message=error.description, error=error.description), error.code
    description = CRM_ERROR_MESSAGES[error.code]
    if error.code == 403:
        return render_template("forbidden.html", lang="ru", description=description), 403
    if error.code == 400:
        description = error.description
    return render_template("crm/error.html", description=description), error.code


def audit(action, target_type, target_id, **details):
    # The request's transaction may have started before another writer took the row lock.
    db.session.add(AuditEvent(
        user_id=g.user.id, action=action, target_type=target_type, target_id=str(target_id), details=details,
        created_at=func.clock_timestamp(),
    ))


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


@crm.get("/notifications")
def notifications():
    visible_ids = request.args.getlist("ticket_id", type=int)
    if len(visible_ids) > 30 or any(not 1 <= ticket_id <= 2**31 - 1 for ticket_id in visible_ids):
        abort(400)
    newer_customer_reply = db.select(SupportMessage.id).where(
        SupportMessage.ticket_id == SupportTicket.id,
        SupportMessage.author_role == "customer",
        SupportMessage.id > func.coalesce(SupportTicketRead.message_id, -1),
    ).correlate(SupportTicket, SupportTicketRead).exists()
    unread_tickets = (
        db.select(func.count()).select_from(SupportTicket)
        .outerjoin(SupportTicketRead, (SupportTicketRead.ticket_id == SupportTicket.id)
                   & (SupportTicketRead.admin_id == g.user.id))
        .where(((SupportTicket.author_role == "customer") & SupportTicketRead.message_id.is_(None))
               | newer_customer_reply)
    )
    active_jobs = db.select(func.count()).select_from(GenerationJob).where(
        GenerationJob.state.in_(queue.ACTIVE_STATES),
    )
    if visible_ids:
        counts = unread_tickets.add_columns(
            func.array_agg(SupportTicket.id).filter(SupportTicket.id.in_(visible_ids)),
            active_jobs.scalar_subquery(),
        )
        unread, unread_visible, active = db.session.execute(counts).one()
        return jsonify(tickets=unread, jobs=active, unread_ticket_ids=unread_visible or [])
    unread, active = db.session.execute(db.select(
        unread_tickets.scalar_subquery(), active_jobs.scalar_subquery(),
    )).one()
    return jsonify(tickets=unread, jobs=active)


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
    recent = metrics.last_seen is not None and queue.fresh_contact(metrics.as_of, metrics.last_seen)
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
    replies = db.select(func.count()).where(SupportMessage.ticket_id == SupportTicket.id).scalar_subquery()
    latest = (db.select(SupportMessage.body).where(SupportMessage.ticket_id == SupportTicket.id)
              .order_by(SupportMessage.created_at.desc(), SupportMessage.id.desc()).limit(1).scalar_subquery())
    tickets = db.session.execute(
        db.select(SupportTicket, replies + 1, func.left(func.coalesce(latest, SupportTicket.body), 181))
        .where(SupportTicket.customer_id == user_id).order_by(SupportTicket.last_message_at.desc(), SupportTicket.id.desc())
    ).all()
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
    subject, body, errors = ticket_fields()
    if errors:
        return customer_form_error(user_id, "ticket", errors)
    ticket = SupportTicket(customer_id=user_id, author_id=g.user.id, author_role="admin", subject=subject, body=body)
    db.session.add(ticket)
    db.session.flush()
    audit("crm_ticket_opened", "support_ticket", ticket.id, customer_id=user_id)
    db.session.commit()
    return user_redirect(user_id)


@crm.post("/users/<int:user_id>/tickets/<int:ticket_id>/status")
def change_ticket_status(user_id, ticket_id):
    ticket = get_ticket(ticket_id, customer_id=user_id, lock=True)
    error = change_status(ticket)
    if error:
        return customer_form_error(user_id, "status", {"status": error}, ticket_id=ticket_id)
    return user_redirect(user_id)


def change_status(ticket):
    check_fields("status")
    status = request.form.get("status")
    if status != ticket.status and status not in TICKET_TRANSITIONS[ticket.status]:
        return "Выберите допустимый статус обращения."
    if status != ticket.status:
        audit("crm_ticket_status_changed", "support_ticket", ticket.id,
              customer_id=ticket.customer_id, previous_status=ticket.status, status=status)
        ticket.status = status
        db.session.commit()


@crm.get("/tickets")
def tickets():
    status = request.args.get("status", "")
    if status and status not in TICKET_STATES:
        abort(400, description="Выберите допустимый статус обращения.")
    page_number = request.args.get("page", 1, type=int)
    if not 1 <= page_number <= 2**31 - 1:
        abort(404)
    query = db.select(SupportTicket, User.username).join(User, User.id == SupportTicket.customer_id)
    if status:
        query = query.where(SupportTicket.status == status)
    rows = db.session.execute(query.order_by(SupportTicket.last_message_at.desc(), SupportTicket.id.desc())
                              .offset((page_number - 1) * 30).limit(31)).all()
    if not rows and page_number > 1:
        abort(404)
    return render_template("crm/tickets.html", rows=rows[:30], status=status, states=TICKET_STATES,
                           page=page_number, has_next=len(rows) > 30)


def render_ticket(ticket, *, error=None, status_error=None, body=""):
    customer = db.session.get(User, ticket.customer_id)
    messages = thread(ticket)
    last_customer_message_id = max(
        (message.id for message in messages if message.author_role == "customer"),
        default=0 if ticket.author_role == "customer" else None,
    )
    return render_template("crm/ticket.html", ticket=ticket, customer=customer, messages=messages,
                           last_customer_message_id=last_customer_message_id,
                           transitions=TICKET_TRANSITIONS[ticket.status], error=error,
                           status_error=status_error, body=body)


@crm.get("/tickets/<int:ticket_id>")
def ticket_detail(ticket_id):
    return render_ticket(get_ticket(ticket_id))


@crm.post("/tickets/<int:ticket_id>/read")
def ticket_read(ticket_id):
    ticket = get_ticket(ticket_id)
    check_fields("message_id")
    value = request.form.get("message_id", "")
    if not value.isascii() or not value.isdecimal() or len(value) > 10 or int(value) > 2**31 - 1:
        abort(400, description="Укажите корректный ID сообщения.")
    message_id = int(value)
    if message_id == 0:
        if ticket.author_role != "customer":
            abort(404)
    elif db.session.scalar(db.select(SupportMessage.id).where(
        SupportMessage.id == message_id, SupportMessage.ticket_id == ticket.id,
        SupportMessage.author_role == "customer",
    )) is None:
        abort(404)
    # Replies in each ticket are inserted under its row lock. Their IDs advance
    # in order, and a delayed tab must never move the read position backwards.
    mark = insert(SupportTicketRead).values(admin_id=g.user.id, ticket_id=ticket.id, message_id=message_id)
    db.session.execute(mark.on_conflict_do_update(
        index_elements=[SupportTicketRead.admin_id, SupportTicketRead.ticket_id],
        set_={"message_id": mark.excluded.message_id},
        where=SupportTicketRead.message_id < mark.excluded.message_id,
    ))
    db.session.commit()
    return "", 204


@crm.post("/tickets/<int:ticket_id>/messages")
def ticket_reply(ticket_id):
    ticket = get_ticket(ticket_id, lock=True)
    if ticket.status == "closed":
        return render_ticket(ticket, error="Сначала откройте обращение повторно."), 409
    body, error = reply_fields()
    if error:
        return render_ticket(ticket, error=error, body=body), 400
    add_reply(ticket, body, "admin")
    audit("crm_ticket_replied", "support_ticket", ticket.id, customer_id=ticket.customer_id)
    db.session.commit()
    return redirect(url_for("crm.ticket_detail", ticket_id=ticket_id), code=303)


@crm.post("/tickets/<int:ticket_id>/status")
def ticket_status(ticket_id):
    ticket = get_ticket(ticket_id, lock=True)
    error = change_status(ticket)
    if error:
        return render_ticket(ticket, status_error=error), 400
    return redirect(url_for("crm.ticket_detail", ticket_id=ticket_id), code=303)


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
    return render_job(job_id)


def render_job(job_id, *, retry_error=None):
    job = db.get_or_404(GenerationJob, job_id)
    status = job.state
    now = queue.database_time() if status == "running" else None
    if now is not None and not queue.live(job, now):
        status = "failed" if job.attempts >= queue.MAX_ATTEMPTS else "queued"
    expired = job.state == "running" and status != "running"
    error = queue.LEASE_EXPIRED if expired else job.last_error
    error_at = job.lease_expires_at if expired else job.last_error_at
    ended_at = None
    if status in ("succeeded", "failed"):
        ended_at = job.lease_expires_at if expired else job.finished_at
    elif status == "running":
        ended_at = now
    elapsed = None
    if ended_at and job.first_started_at:
        elapsed = (queue.as_utc(ended_at) - queue.as_utc(job.first_started_at)).total_seconds()
    return render_template("crm/job.html", job=job, status=status, error=ERROR_DETAILS.get(error), error_at=error_at,
                           max_attempts=queue.MAX_ATTEMPTS, retry_error=retry_error, elapsed=elapsed,
                           refresh_url=url_for("crm.job_detail", job_id=job_id), refresh_interval=REFRESH_INTERVAL)


@crm.post("/jobs/<uuid:job_id>/retry")
def retry_job(job_id):
    owner = db.session.scalar(db.select(GenerationJob.owner_id).where(GenerationJob.id == job_id))
    if owner is None:
        abort(404)
    queue.lock_owner(owner)
    queue.expire_leases(GenerationJob.owner_id == owner)
    job = db.get_or_404(GenerationJob, job_id, with_for_update=True)
    message = None
    if job.state != "failed":
        message = "Повторить можно только задачу с ошибкой."
    elif queue.active_job(owner) is not None:
        message = queue.ACTIVE_JOB_MESSAGE
    if message:
        if request.mimetype not in {"application/x-www-form-urlencoded", "multipart/form-data"}:
            if message == queue.ACTIVE_JOB_MESSAGE:
                return jsonify(success=False, code=queue.ACTIVE_JOB_EXISTS, message=message, error=message), 409
            abort(409, description=message)
        db.session.rollback()
        return render_job(job_id, retry_error=message), 409
    audit("crm_job_retried", "generation_job", job.id, previous_attempts=job.attempts, last_error=job.last_error)
    job.state = "queued"
    job.attempts = 0
    job.finished_at = None
    db.session.commit()
    return redirect(url_for("crm.job_detail", job_id=job_id), code=303)
