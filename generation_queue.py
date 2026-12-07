"""Transactions for the single-slot PostgreSQL generation queue."""
from datetime import timedelta
from uuid import uuid4

from sqlalchemy import case, func, select, update

from structo_db import GenerationJob as Job, db


LEASE = timedelta(seconds=60)
MAX_ATTEMPTS = 3
CLAIM_LOCK = 0x53545203
LEASE_EXPIRED = "lease_expired"
WORKER_FAILED = "worker_failed"


def expire_leases(*scope):
    return db.session.execute(
        update(Job)
        .where(Job.state == "running", Job.lease_expires_at <= func.clock_timestamp(), *scope)
        .values(
            state=case((Job.attempts >= MAX_ATTEMPTS, "failed"), else_="queued"),
            lease_token=None, lease_expires_at=None,
            last_error=LEASE_EXPIRED, last_error_at=func.clock_timestamp(),
        )
    ).rowcount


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
        expires_at = database_time() + LEASE
        job.state = "running"
        job.attempts += 1
        job.lease_token = uuid4()
        job.lease_expires_at = expires_at
    return job


def database_time():
    return db.session.scalar(select(func.clock_timestamp()))


def lock_attempt(job_id, token):
    return db.session.scalar(
        select(Job).where(Job.id == job_id, Job.lease_token == token).with_for_update()
    )


def live(job, now):
    return job is not None and job.state == "running" and job.lease_expires_at > now


def retry_or_fail(job, now):
    job.state = "failed" if job.attempts == MAX_ATTEMPTS else "queued"
    job.lease_token = None
    job.lease_expires_at = None
    job.last_error = WORKER_FAILED
    job.last_error_at = now


def filename(job_id):
    return f"job-{job_id.hex}.obj"
