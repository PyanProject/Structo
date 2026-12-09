"""Transactions for the single-slot PostgreSQL generation queue."""
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import case, func, select, update
from sqlalchemy.dialects.postgresql import insert

from structo_db import GenerationError, GenerationJob as Job, WorkerHeartbeat, db


LEASE = timedelta(seconds=60)
MAX_ATTEMPTS = 3
CLAIM_LOCK = 0x53545203
LEASE_EXPIRED = "lease_expired"
WORKER_FAILED = "worker_failed"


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
        job.lease_expires_at = now + LEASE
    return job


def database_time():
    return db.session.scalar(select(func.clock_timestamp()))


def worker_status():
    now = func.statement_timestamp(type_=db.DateTime(timezone=True))
    last_seen = select(WorkerHeartbeat.last_seen_at).where(WorkerHeartbeat.id == 1).scalar_subquery()
    busy = select(Job.id).where(Job.state == "running", Job.lease_expires_at > now).exists()
    as_of, seen, running = db.session.execute(select(now, last_seen, busy)).one()
    if seen is None:
        return "offline", "missing"
    if as_of - seen >= LEASE:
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
    return job is not None and job.state == "running" and job.lease_expires_at > now


def retry_or_fail(job, now):
    job.state = "failed" if job.attempts == MAX_ATTEMPTS else "queued"
    job.finished_at = now if job.state == "failed" else None
    job.lease_token = None
    job.lease_expires_at = None
    job.last_error = WORKER_FAILED
    job.last_error_at = now
    db.session.add(GenerationError(job_id=job.id, code=WORKER_FAILED, occurred_at=now))


def filename(job_id):
    return f"job-{job_id.hex}.obj"
