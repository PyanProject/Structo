"""Owner-scoped support pages and shared ticket operations."""

from unicodedata import category

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for
from sqlalchemy import func

from structo_db import SupportMessage, SupportTicket, db


support = Blueprint("support", __name__, url_prefix="/account/support")
TICKET_STATES = ("open", "in_progress", "closed")
TICKET_TRANSITIONS = {
    "open": ("in_progress", "closed"),
    "in_progress": ("open", "closed"),
    "closed": ("open",),
}
SUBJECT_LIMIT = 150
BODY_LIMIT = 2000


def form_text(field, label, limit, errors, *, multiline=False):
    value = request.form.get(field, "")
    if multiline:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
    for character in value:
        # Space separators and joiners allow ordinary Unicode text and composed emoji.
        if (character.isprintable() or category(character) == "Zs"
                or character in "\u200c\u200d" or (multiline and character in "\n\t")):
            continue
        errors[field] = f"Поле «{label}» содержит недопустимые управляющие символы или символы форматирования."
        break
    if field not in errors and (not value.strip() or len(value) > limit):
        errors[field] = f"Поле «{label}» должно содержать от 1 до {limit} символов."
    return value


def check_fields(*fields):
    if (request.mimetype not in {"application/x-www-form-urlencoded", "multipart/form-data"}
            or request.files or set(request.form) - {*fields, "csrf_token"}
            or any(len(values) != 1 for _, values in request.form.lists())):
        abort(400, description="Недопустимые параметры обращения.")


def ticket_fields():
    check_fields("subject", "body")
    errors = {}
    subject = form_text("subject", "Тема", SUBJECT_LIMIT, errors)
    body = form_text("body", "Описание", BODY_LIMIT, errors, multiline=True)
    return subject, body, errors


def reply_fields():
    check_fields("body")
    errors = {}
    body = form_text("body", "Сообщение", BODY_LIMIT, errors, multiline=True)
    return body, errors.get("body")


def get_ticket(ticket_id, *, customer_id=None, lock=False):
    if not 1 <= ticket_id <= 2**31 - 1:
        abort(404)
    query = db.select(SupportTicket).where(SupportTicket.id == ticket_id)
    if customer_id is not None:
        query = query.where(SupportTicket.customer_id == customer_id)
    if lock:
        query = query.with_for_update()
    return db.first_or_404(query)


def thread(ticket):
    return db.session.scalars(db.select(SupportMessage).filter_by(ticket_id=ticket.id)
                              .order_by(SupportMessage.created_at, SupportMessage.id)).all()


def add_reply(ticket, body, role):
    # Callers hold the ticket row lock. Use the actual write time, not the transaction start.
    posted_at = db.session.scalar(db.select(func.greatest(func.clock_timestamp(), ticket.last_message_at)))
    db.session.add(SupportMessage(ticket_id=ticket.id, author_id=g.user.id, author_role=role,
                                  created_at=posted_at, body=body))
    ticket.last_message_at = posted_at


def render_list(*, errors=None, values=None):
    query = (db.select(SupportTicket).filter_by(customer_id=g.user.id)
             .order_by(SupportTicket.last_message_at.desc(), SupportTicket.id.desc()))
    tickets = db.paginate(query, per_page=30, max_per_page=30)
    return render_template("support/list.html", tickets=tickets, errors=errors or {}, values=values or {})


@support.get("")
def index():
    return render_list()


@support.post("")
def create():
    subject, body, errors = ticket_fields()
    if errors:
        return render_list(errors=errors, values={"subject": subject, "body": body}), 400
    ticket = SupportTicket(customer_id=g.user.id, author_id=g.user.id, author_role="customer",
                           subject=subject, body=body)
    db.session.add(ticket)
    db.session.flush()
    target = url_for("support.detail", ticket_id=ticket.id)
    db.session.commit()
    flash("Обращение создано.", "support")
    return redirect(target, code=303)


def render_detail(ticket, *, error=None, body=""):
    return render_template("support/detail.html", ticket=ticket, messages=thread(ticket), error=error, body=body)


@support.get("/<int:ticket_id>")
def detail(ticket_id):
    return render_detail(get_ticket(ticket_id, customer_id=g.user.id))


@support.post("/<int:ticket_id>/messages")
def reply(ticket_id):
    ticket = get_ticket(ticket_id, customer_id=g.user.id, lock=True)
    if ticket.status == "closed":
        return render_detail(ticket, error="Обращение закрыто. Ответ можно отправить после повторного открытия."), 409
    body, error = reply_fields()
    if error:
        return render_detail(ticket, error=error, body=body), 400
    add_reply(ticket, body, "customer")
    db.session.commit()
    flash("Сообщение отправлено.", "support")
    return redirect(url_for("support.detail", ticket_id=ticket_id), code=303)
