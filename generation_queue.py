"""Transactions for the single-slot PostgreSQL generation queue."""
from datetime import timedelta, timezone
from uuid import uuid4

from sqlalchemy import case, func, select, update
from sqlalchemy.dialects.postgresql import insert

from generation_artifacts import ARTIFACT_TOO_LARGE
from structo_db import GenerationError, GenerationJob as Job, User, WorkerHeartbeat, db


LEASE = timedelta(seconds=60)
MAX_ATTEMPTS = 3
CLAIM_LOCK = 0x53545203
LEASE_EXPIRED = "lease_expired"
WORKER_FAILED = "worker_failed"
ACTIVE_STATES = ("queued", "running")
ACTIVE_JOB_EXISTS = "active_job_exists"
ACTIVE_JOB_MESSAGE = "У вас уже есть активная задача. Дождитесь её завершения, чтобы создать новую модель"


def lock_owner(owner_id):
    # Every path that increases the active count must lock the same owner first.
    # PostgreSQL FOR NO KEY UPDATE coexists with the worker's foreign-key checks.
    db.session.execute(select(User.id).where(User.id == owner_id).with_for_update(key_share=True)).scalar_one()


def active_job(owner_id):
    return db.session.scalar(
        select(Job).where(Job.owner_id == owner_id, Job.state.in_(ACTIVE_STATES))
        .order_by((Job.state == "running").desc(), Job.created_at, Job.id).limit(1)
    )


def current_job(owner_id):
    # One snapshot selects both the active job and the fallback terminal result.
    active = Job.state.in_(ACTIVE_STATES)
    order = case((Job.state == "running", 0), (Job.state == "queued", 1), else_=2)
    return db.session.scalar(
        select(Job).where(Job.owner_id == owner_id)
        .order_by(order, case((active, Job.created_at)), case((active, Job.id)),
                  func.coalesce(Job.finished_at, Job.created_at).desc(), Job.created_at.desc(), Job.id.desc()).limit(1)
    )


def expired_lease(now):
    return (Job.state == "running") & (Job.lease_expires_at <= now)


def expire_leases(*scope):
    expired = db.session.execute(
        update(Job)
        .where(expired_lease(func.clock_timestamp()), *scope)
        .values(
            state=case((Job.attempts >= MAX_ATTEMPTS, "failed"), else_="queued"),
            finished_at=case((Job.attempts >= MAX_ATTEMPTS, Job.lease_expires_at)),
            last_error=LEASE_EXPIRED, last_error_at=Job.lease_expires_at,
            lease_token=None, lease_expires_at=None,
        )
        .returning(Job.id, Job.last_error_at)
    ).all()
    for job_id, occurred_at in expired:
        db.session.add(GenerationError(job_id=job_id, code=LEASE_EXPIRED, occurred_at=occurred_at))
    return len(expired)


def claim():
    # Serialize the empty-slot check and assignment even when there are no running rows to lock.
    if not db.session.scalar(select(func.pg_try_advisory_xact_lock(CLAIM_LOCK, func.hashtext(func.current_schema())))):
        return None
    expire_leases()
    if db.session.scalar(select(Job.id).where(Job.state == "running")) is not None:
        return None
    job = db.session.scalar(
        select(Job).where(Job.state == "queued", Job.attempts < MAX_ATTEMPTS)
        .order_by(Job.created_at, Job.id).limit(1).with_for_update()
    )
    if job is not None:
        now = database_time()
        if job.first_claim_pending:
            job.first_claim_pending = False
            job.first_started_at = now
        job.state = "running"
        job.attempts += 1
        job.lease_token = uuid4()
        job.lease_expires_at = as_utc(now) + LEASE
    return job


def database_time():
    return db.session.scalar(select(func.clock_timestamp()))


def as_utc(value):
    # Arithmetic on two datetimes sharing a zone ignores changes in the UTC offset.
    # SQLite test clocks already supply naive UTC.
    return value.astimezone(timezone.utc) if value.tzinfo is not None else value


def fresh_contact(as_of, seen):
    return as_utc(as_of) - as_utc(seen) < LEASE


def worker_status():
    now = func.statement_timestamp(type_=db.DateTime(timezone=True))
    last_seen = select(WorkerHeartbeat.last_seen_at).where(WorkerHeartbeat.id == 1).scalar_subquery()
    busy = select(Job.id).where(Job.state == "running", Job.lease_expires_at > now).exists()
    as_of, seen, running = db.session.execute(select(now, last_seen, busy)).one()
    if seen is None:
        return "offline", "missing"
    if not fresh_contact(as_of, seen):
        return "offline", "stale"
    return ("busy" if running else "available"), "fresh"


def record_worker_contact(now):
    heartbeat = insert(WorkerHeartbeat).values(id=1, last_seen_at=now)
    db.session.execute(heartbeat.on_conflict_do_update(
        index_elements=[WorkerHeartbeat.id],
        set_={"last_seen_at": func.greatest(WorkerHeartbeat.last_seen_at, heartbeat.excluded.last_seen_at)},
    ))


def lock_attempt(job_id, token):
    return db.session.scalar(
        select(Job).where(Job.id == job_id, Job.lease_token == token).with_for_update()
    )


def live(job, now):
    return job is not None and job.state == "running" and as_utc(job.lease_expires_at) > as_utc(now)


def retry_or_fail(job, now, reason=WORKER_FAILED):
    terminal = reason == ARTIFACT_TOO_LARGE or job.attempts == MAX_ATTEMPTS
    job.state = "failed" if terminal else "queued"
    job.finished_at = now if job.state == "failed" else None
    job.lease_token = None
    job.lease_expires_at = None
    job.last_error = reason
    job.last_error_at = now
    db.session.add(GenerationError(job_id=job.id, code=reason, occurred_at=now))


def filename(job_id):
    return f"job-{job_id.hex}.obj"
