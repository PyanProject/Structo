import importlib.util
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from werkzeug.security import generate_password_hash

from generation_queue import MAX_ATTEMPTS, database_time
from structo_db import (
    AuditEvent, CustomerNote, GenerationError, GenerationJob, SupportTicket, User, WorkerHeartbeat, db, postgres_url,
)


ROOT = Path(__file__).resolve().parents[1]
OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


@unittest.skipUnless(os.environ.get("STRUCTO_TEST_DATABASE_URL"), "Set STRUCTO_TEST_DATABASE_URL for PostgreSQL 17 tests")
class CRMTests(unittest.TestCase):
    def setUp(self):
        test_url = postgres_url("STRUCTO_TEST_DATABASE_URL")
        main_url = os.environ.get("STRUCTO_DATABASE_URL")
        self.assertTrue(test_url.database.endswith("_test") and
                        (not main_url or test_url.database != make_url(main_url).database),
                        "Use a separate disposable PostgreSQL database with a name ending in _test.")
        schema = "structo_crm_" + token_hex(8)
        engine = create_engine(test_url, hide_parameters=True, connect_args={"connect_timeout": 5})
        self.addCleanup(engine.dispose)
        try:
            with engine.begin() as connection:
                self.assertEqual(int(connection.scalar(text("SHOW server_version_num"))) // 10000, 17)
                self.assertFalse(inspect(connection).get_table_names(schema="public"),
                                 "Use an empty disposable database for this test.")
                connection.execute(text(f"CREATE SCHEMA {schema}"))
        except OperationalError:
            self.fail("Could not provision a schema in the disposable PostgreSQL 17 database.")

        def drop_schema():
            with engine.begin() as connection:
                connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))

        self.addCleanup(drop_schema)
        self.worker_token = token_hex(32)
        environment = patch.dict(os.environ, {
            "STRUCTO_DATABASE_URL": os.environ["STRUCTO_TEST_DATABASE_URL"],
            "PGOPTIONS": f"-c search_path={schema}",
            "STRUCTO_WORKER_TOKEN": self.worker_token,
            "STRUCTO_SECRET_KEY": token_hex(32),
            "STRUCTO_SECURE_COOKIES": "",
        })
        environment.start()
        self.addCleanup(environment.stop)
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        spec = importlib.util.spec_from_file_location("structo_crm_test_app", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.app = module.app
        artifacts = TemporaryDirectory()
        self.addCleanup(artifacts.cleanup)
        self.app.config.update(TESTING=True, ARTIFACT_ROOT=Path(artifacts.name).resolve())
        self.password = token_hex(16)
        with self.app.app_context():
            self.addCleanup(db.engine.dispose)
            admin, member, other = [
                User(username=name, email=f"{name}@example.invalid", role=role,
                     password=generate_password_hash(self.password, method="pbkdf2:sha256:1000"))
                for name, role in (("demo-admin", "admin"), ("demo-member", "member"), ("demo-other", "member"))
            ]
            db.session.add_all([admin, member, other])
            db.session.flush()
            self.admin_id, self.member_id, self.other_id = admin.id, member.id, other.id
            db.session.commit()
        self.user_path = f"/admin/users/{self.member_id}"
        self.admin = self.sign_in("demo-admin")
        self.member = self.sign_in("demo-member")

    def sign_in(self, username):
        client = self.app.test_client()
        self.assertEqual(client.get("/generate").status_code, 200)
        response = client.post("/auth", headers={"X-CSRF-Token": client.get_cookie("structo_csrf").value},
                               json={"action": "login", "username": username, "password": self.password})
        self.assertEqual(response.status_code, 200)
        return client

    def post_form(self, path, client=None, **data):
        client = client or self.admin
        return client.post(path, data={"csrf_token": client.get_cookie("structo_csrf").value, **data})

    def worker_post(self, path, lease=None, **kwargs):
        headers = {"Authorization": f"Bearer {self.worker_token}"}
        if lease is not None:
            headers["X-Structo-Lease"] = lease
        return self.app.test_client().post(f"/worker/{path}", headers=headers, **kwargs)

    def submit_job(self):
        response = self.member.post("/generate_model", json={"prompt": "Synthetic blue cube"},
                                    headers={"X-CSRF-Token": self.member.get_cookie("structo_csrf").value})
        self.assertEqual(response.status_code, 202)
        return response.json["job_id"]

    def test_dashboard_aggregates_real_rows_and_omits_unknown_timings(self):
        empty = self.admin.get("/admin/")
        self.assertEqual(empty.status_code, 200)
        for message in (b"No generation jobs yet.", b"No completed jobs yet.", b"No queue timing recorded.",
                        b"No wall timing recorded.", b"No worker contact recorded."):
            self.assertIn(message, empty.data)

        with self.app.app_context():
            created = database_time() - timedelta(seconds=100)
            db.session.add_all([
                GenerationJob(owner_id=self.member_id, prompt="Synthetic", state="succeeded", lease_token=uuid4(),
                              created_at=created, first_started_at=created + timedelta(seconds=10),
                              finished_at=created + timedelta(seconds=60)),
                GenerationJob(owner_id=self.member_id, prompt="Synthetic", state="succeeded", lease_token=uuid4(),
                              created_at=created),
                GenerationJob(owner_id=self.member_id, prompt="Synthetic", state="failed", created_at=created,
                              first_started_at=created + timedelta(seconds=20),
                              finished_at=created + timedelta(seconds=90)),
                GenerationJob(owner_id=self.member_id, prompt="Synthetic", state="running", lease_token=uuid4(),
                              attempts=MAX_ATTEMPTS, lease_expires_at=created + timedelta(seconds=90),
                              created_at=created, first_started_at=created + timedelta(seconds=30)),
                GenerationJob(owner_id=self.member_id, prompt="Synthetic", created_at=created),
            ])
            db.session.commit()

        response = self.admin.get("/admin/dashboard")
        self.assertEqual(response.status_code, 200)
        for metric in (b"Total jobs</dt><dd>5", b"Queued</dt><dd>1", b"Running</dt><dd>0",
                       b"Succeeded</dt><dd>2", b"Failed</dt><dd>2", b"50.0%", b"2 of 4 completed jobs",
                       b"20.0 s", b"80.0 s"):
            self.assertIn(metric, response.data)
        self.assertEqual(response.data.count(b"3 measured"), 2)
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.filter_by(state="running").count(), 1)

    def test_worker_contact_and_timing_are_recorded_by_authenticated_requests(self):
        self.assertEqual(self.app.test_client().post("/worker/claim").status_code, 401)
        with self.app.app_context():
            self.assertIsNone(db.session.get(WorkerHeartbeat, 1))
        self.assertEqual(self.worker_post("claim").status_code, 204)
        self.assertIn(b"Recently seen", self.admin.get("/admin/dashboard").data)
        with self.app.app_context():
            heartbeat = db.session.get(WorkerHeartbeat, 1)
            heartbeat.last_seen_at = database_time() - timedelta(seconds=61)
            db.session.commit()
        self.assertIn(b"Stale", self.admin.get("/admin/dashboard").data)

        job_id = self.submit_job()
        claim = self.worker_post("claim").json
        path = f"jobs/{job_id}"
        self.assertIn(b"Running</dt><dd>1", self.admin.get("/admin/dashboard").data)
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            started = job.first_started_at
            seen = db.session.get(WorkerHeartbeat, 1).last_seen_at
            self.assertGreaterEqual(started, job.created_at)
        self.assertEqual(self.worker_post(path + "/heartbeat", str(uuid4())).status_code, 409)
        with self.app.app_context():
            self.assertEqual(db.session.get(WorkerHeartbeat, 1).last_seen_at, seen)
        self.assertEqual(self.worker_post(path + "/heartbeat", claim["lease_token"]).status_code, 204)
        with self.app.app_context():
            self.assertGreater(db.session.get(WorkerHeartbeat, 1).last_seen_at, seen)
        self.assertEqual(self.worker_post(path + "/fail", claim["lease_token"]).status_code, 204)
        replacement = self.worker_post("claim").json
        self.assertEqual(replacement["job_id"], job_id)
        self.assertEqual(self.worker_post(path + "/complete", replacement["lease_token"],
                                         data=OBJ, content_type="model/obj").status_code, 204)
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            self.assertEqual(job.first_started_at, started)
            self.assertGreater(job.finished_at, started)
        self.assertIn(b"100.0%", self.admin.get("/admin/dashboard").data)

    def test_public_worker_status_tracks_contact_and_active_claim(self):
        public = self.app.test_client()

        def assert_status(status, heartbeat):
            response = public.get("/check_generator_status")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json, {"status": status, "heartbeat": heartbeat})

        assert_status("offline", "missing")
        self.assertEqual(self.worker_post("claim").status_code, 204)
        assert_status("available", "fresh")
        with self.app.app_context():
            db.session.get(WorkerHeartbeat, 1).last_seen_at = database_time() - timedelta(seconds=61)
            db.session.commit()
        assert_status("offline", "stale")
        job_id = self.submit_job()
        self.assertEqual(self.worker_post("claim").json["job_id"], job_id)
        assert_status("busy", "fresh")

    def test_monitoring_migration_preserves_known_errors_without_inventing_legacy_timings(self):
        config = Config(str(ROOT / "alembic.ini"))
        command.downgrade(config, "20261207_03")
        known_error, unknown_history = uuid4(), uuid4()
        with self.app.app_context(), db.engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO generation_job (id, owner_id, prompt, last_error, last_error_at) VALUES "
                "(:known_error, :owner, 'Synthetic', 'worker_failed', now()), "
                "(:unknown_history, :owner, 'Synthetic', NULL, NULL)"
            ), {"known_error": known_error, "unknown_history": unknown_history, "owner": self.member_id})
        command.upgrade(config, "head")
        with self.app.app_context():
            entry = GenerationError.query.one()
            self.assertEqual((entry.job_id, entry.code, entry.occurred_at),
                             (known_error, "worker_failed", db.session.get(GenerationJob, known_error).last_error_at))
            self.assertTrue(all(job.finished_at is None for job in GenerationJob.query.all()))
        for _ in range(2):
            claim = self.worker_post("claim").json
            self.assertEqual(self.worker_post(f"jobs/{claim['job_id']}/complete", claim["lease_token"],
                                             data=OBJ, content_type="model/obj").status_code, 204)
        with self.app.app_context():
            for job in GenerationJob.query.all():
                self.assertIsNone(job.first_started_at)
                self.assertIsNotNone(job.finished_at)

    def test_error_journal_preserves_attempts_and_filters_persisted_and_elapsed_leases(self):
        journal = "/admin/errors"
        self.assertIn(b"No generation errors recorded.", self.admin.get(journal).data)
        job_id = self.submit_job()
        job_link = f"/admin/jobs/{job_id}".encode()
        for _ in range(MAX_ATTEMPTS - 1):
            claim = self.worker_post("claim").json
            self.assertEqual(self.worker_post(f"jobs/{job_id}/fail", claim["lease_token"]).status_code, 204)
        claim = self.worker_post("claim").json
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            job.lease_expires_at = database_time() - timedelta(seconds=1)
            db.session.commit()
            lease_expired_at = job.lease_expires_at
        self.assertEqual(self.admin.get(journal).data.count(job_link), MAX_ATTEMPTS)
        self.assertEqual(self.admin.get(journal, query_string={"code": "lease_expired", "job": job_id})
                         .data.count(job_link), 1)
        self.assertEqual(self.worker_post("claim").status_code, 204)
        self.assertEqual(self.admin.get(journal).data.count(job_link), MAX_ATTEMPTS)
        self.assertEqual(self.post_form(f"/admin/jobs/{job_id}/retry").status_code, 303)
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            self.assertIsNone(job.finished_at)
            self.assertEqual(GenerationError.query.filter_by(code="lease_expired").one().occurred_at, lease_expired_at)
            older = GenerationError.query.filter_by(code="worker_failed").order_by(GenerationError.id).first()
            older.occurred_at = database_time() - timedelta(days=2)
            db.session.commit()
        filters = {"code": "worker_failed", "period": "24h", "job": job_id}
        filtered = self.admin.get(journal, query_string=filters)
        self.assertEqual(filtered.status_code, 200)
        self.assertEqual(filtered.data.count(job_link), 1)
        self.assertNotIn(claim["lease_token"].encode(), filtered.data)
        self.assertNotIn(b"Synthetic blue cube", filtered.data)
        self.assertEqual(self.admin.get(journal, query_string={**filters, "period": "7d"})
                         .data.count(job_link), 2)
        self.assertIn(b"No generation errors match these filters.",
                      self.admin.get(journal, query_string={**filters, "job": str(uuid4())}).data)
        for invalid in ({"code": "invalid"}, {"period": "invalid"}, {"job": "invalid"}):
            self.assertEqual(self.admin.get(journal, query_string=invalid).status_code, 400)

        with self.app.app_context():
            now = database_time()
            db.session.add_all(GenerationError(job_id=UUID(job_id), code="worker_failed", occurred_at=now)
                               for _ in range(30))
            db.session.commit()
        first = self.admin.get(journal, query_string=filters)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.data.count(job_link), 30)
        self.assertIn(b"page=2&amp;code=worker_failed&amp;period=24h", first.data)
        second = self.admin.get(journal, query_string={**filters, "page": 2})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.data.count(job_link), 1)

    def test_member_denied_on_every_crm_read_and_mutation(self):
        job_id = self.submit_job()
        with self.app.app_context():
            ticket = SupportTicket(customer_id=self.member_id, author_id=self.admin_id,
                                   subject="Synthetic ticket", body="Synthetic description")
            db.session.add(ticket)
            db.session.flush()
            ticket_id = ticket.id
            db.session.commit()

        anonymous = self.app.test_client()
        for path in ("/admin/", "/admin/dashboard", "/admin/errors", "/admin/errors?code=worker_failed",
                     "/admin/users", self.user_path, "/admin/jobs", f"/admin/jobs/{job_id}"):
            with self.subTest(path=path):
                self.assertEqual(self.member.get(path).status_code, 403)
                response = anonymous.get(path)
                self.assertEqual(response.status_code, 302)
                self.assertTrue(response.location.startswith("/login?next="))
                self.assertEqual(anonymous.get(response.location).status_code, 200)
        self.assertEqual(anonymous.get("/generate").status_code, 200)
        for path, data in (
            (f"{self.user_path}/tariff", {"tariff": "pro"}),
            (f"{self.user_path}/notes", {"body": "Synthetic note"}),
            (f"{self.user_path}/tickets", {"subject": "Synthetic ticket", "body": "Synthetic description"}),
            (f"{self.user_path}/tickets/{ticket_id}/status", {"status": "closed"}),
            (f"/admin/jobs/{job_id}/retry", {}),
        ):
            with self.subTest(path=path):
                self.assertEqual(self.post_form(path, self.member, **data).status_code, 403)
                self.assertEqual(self.post_form(path, anonymous, **data).status_code, 401)
        self.assertNotIn(b"/admin/dashboard", self.member.get("/account").data, "Member account links to CRM.")
        with self.app.app_context():
            self.assertEqual(db.session.get(User, self.member_id).subscription, 1)
            self.assertEqual(db.session.get(SupportTicket, ticket_id).status, "open")
            self.assertEqual(db.session.get(GenerationJob, UUID(job_id)).state, "queued")
            self.assertEqual(CustomerNote.query.count(), 0)
            self.assertEqual(SupportTicket.query.count(), 1)
            self.assertEqual(AuditEvent.query.count(), 0)

    def test_crm_rechecks_role_and_requires_session_csrf_on_forms(self):
        detail = self.admin.get(self.user_path)
        self.assertEqual(detail.status_code, 200)
        token = self.admin.get_cookie("structo_csrf").value
        self.assertTrue(f'name="csrf_token" value="{token}"'.encode() in detail.data, "Missing form CSRF token.")
        path = f"{self.user_path}/notes"
        for fields in ({"body": "Synthetic note"},
                       {"body": "Synthetic note", "csrf_token": self.member.get_cookie("structo_csrf").value}):
            self.assertEqual(self.admin.post(path, data=fields).status_code, 403)
        self.assertEqual(self.admin.post("/set_language", data={"csrf_token": token}).status_code, 403)
        with self.app.app_context():
            self.assertEqual(AuditEvent.query.count(), 0)
            self.assertEqual(CustomerNote.query.count(), 0)
            db.session.get(User, self.admin_id).role = "member"
            db.session.commit()
        self.assertEqual(self.admin.get(self.user_path).status_code, 403)
        self.assertEqual(self.post_form(path, body="Synthetic note").status_code, 403)

    def test_customer_changes_are_persisted_and_audited(self):
        self.assertIn(b"/admin/dashboard", self.admin.get("/account").data, "Admin account is missing the CRM link.")
        self.assertTrue(self.user_path.encode() in self.admin.get("/admin/users").data, "User list is missing the customer.")
        self.assertEqual(self.post_form(f"{self.user_path}/tariff", tariff="missing").status_code, 400)
        self.assertEqual(self.post_form(f"{self.user_path}/tariff", tariff="pro").status_code, 303)
        self.assertEqual(self.member.get("/api/subscription").json["subscription"], 2)
        self.assertEqual(self.post_form(f"{self.user_path}/tariff", tariff="free").status_code, 303)
        self.assertEqual(self.member.get("/api/subscription").json["subscription"], 1)
        self.assertEqual(self.post_form(f"{self.user_path}/notes", body="\0invalid").status_code, 400)
        note_body = "<b>Synthetic note</b>".ljust(2000, "\U0001f7e3")
        response = self.admin.post(f"{self.user_path}/notes", content_type="multipart/form-data",
                                   data={"csrf_token": self.admin.get_cookie("structo_csrf").value, "body": note_body})
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.post_form(f"{self.user_path}/tickets", subject=" ", body="Synthetic description").status_code, 400)
        self.assertEqual(self.post_form(f"{self.user_path}/tickets", subject="Synthetic ticket",
                                        body="Synthetic description").status_code, 303)
        with self.app.app_context():
            ticket_id = SupportTicket.query.one().id
            note = CustomerNote.query.one()
            self.assertTrue(note.body == note_body, "The note was altered in storage.")
            note_id = note.id
        detail = self.admin.get(self.user_path).data
        self.assertTrue(b"&lt;b&gt;Synthetic note&lt;/b&gt;" in detail and b"<b>Synthetic note</b>" not in detail,
                        "Customer detail did not escape the note.")
        self.assertTrue(b"Synthetic ticket" in detail, "Customer detail is missing the ticket.")
        self.assertEqual(self.post_form(f"/admin/users/{self.other_id}/tickets/{ticket_id}/status",
                                        status="closed").status_code, 404)
        path = f"{self.user_path}/tickets/{ticket_id}/status"
        self.assertEqual(self.post_form(path, status="invalid").status_code, 400)
        self.assertEqual(self.post_form(path, status="closed").status_code, 303)
        self.assertTrue(b"Reopen ticket" in self.admin.get(self.user_path).data, "Closed ticket cannot be reopened.")
        self.assertEqual(self.post_form(path, status="open").status_code, 303)
        with self.app.app_context():
            self.assertEqual(db.session.get(SupportTicket, ticket_id).status, "open")
            events = AuditEvent.query.order_by(AuditEvent.id).all()
            self.assertEqual({event.user_id for event in events}, {self.admin_id})
            self.assertEqual([(event.action, event.target_type, event.target_id, event.details) for event in events], [
                ("crm_tariff_assigned", "user", str(self.member_id), {"previous_tariff_id": 1, "tariff_id": 2}),
                ("crm_tariff_assigned", "user", str(self.member_id), {"previous_tariff_id": 2, "tariff_id": 1}),
                ("crm_note_added", "customer_note", str(note_id), {"customer_id": self.member_id}),
                ("crm_ticket_opened", "support_ticket", str(ticket_id), {"customer_id": self.member_id}),
                ("crm_ticket_status_changed", "support_ticket", str(ticket_id),
                 {"customer_id": self.member_id, "previous_status": "open", "status": "closed"}),
                ("crm_ticket_status_changed", "support_ticket", str(ticket_id),
                 {"customer_id": self.member_id, "previous_status": "closed", "status": "open"}),
            ])

    def test_worker_failures_and_concurrent_admin_retry(self):
        job_id = self.submit_job()
        path = f"/admin/jobs/{job_id}"
        retry = path + "/retry"
        self.assertTrue(job_id.encode() in self.admin.get("/admin/jobs").data, "Job list is missing the submitted job.")
        self.assertEqual(self.post_form(retry).status_code, 409)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            claim = self.worker_post("claim").json
            self.assertEqual((claim["job_id"], claim["attempt"]), (job_id, attempt))
            self.assertEqual(self.post_form(retry).status_code, 409)
            self.assertEqual(self.worker_post(f"jobs/{job_id}/fail", claim["lease_token"]).status_code, 204)
        detail = self.admin.get(path).data
        self.assertTrue(b"worker reported a generation or result validation failure" in detail,
                        "Job detail is missing the worker error.")
        self.assertTrue(b"Retry job" in detail, "Failed job is missing the retry action.")
        self.assertTrue(claim["lease_token"].encode() not in detail, "CRM exposed the worker lease token.")
        self.assertEqual(self.admin.post(retry).status_code, 403)

        second_admin_session = self.sign_in("demo-admin")
        barrier = Barrier(2)

        def retry_at_once(client):
            barrier.wait(timeout=5)
            return self.post_form(retry, client).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(retry_at_once, [self.admin, second_admin_session])), [303, 409])
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            self.assertEqual((job.state, job.attempts, job.last_error), ("queued", 0, "worker_failed"))
            self.assertIsNotNone(job.last_error_at)
            event = AuditEvent.query.one()
            self.assertEqual((event.user_id, event.action, event.target_type, event.target_id),
                             (self.admin_id, "crm_job_retried", "generation_job", job_id))
            self.assertEqual(event.details, {"previous_attempts": MAX_ATTEMPTS, "last_error": "worker_failed"})
        claim = self.worker_post("claim").json
        self.assertEqual((claim["job_id"], claim["attempt"]), (job_id, 1))
        self.assertEqual(self.worker_post("claim").status_code, 204)

    def test_expired_final_lease_is_visible_and_retryable(self):
        job_id = self.submit_job()
        self.assertEqual(self.worker_post("claim").status_code, 200)
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            job.attempts = MAX_ATTEMPTS
            job.lease_expires_at = db.func.clock_timestamp() - text("interval '1 second'")
            db.session.commit()
        path = f"/admin/jobs/{job_id}"
        self.assertTrue(b"lease expired" in self.admin.get(path).data, "Job detail is missing the lease expiry.")
        with self.app.app_context():
            self.assertEqual(db.session.get(GenerationJob, UUID(job_id)).state, "running")
            self.assertEqual(AuditEvent.query.count(), 0)
        self.assertEqual(self.post_form(path + "/retry").status_code, 303)
        with self.app.app_context():
            self.assertEqual(db.session.get(GenerationJob, UUID(job_id)).last_error, "lease_expired")
            self.assertEqual(AuditEvent.query.one().details["last_error"], "lease_expired")
        self.assertEqual(self.post_form(f"/admin/jobs/{uuid4()}/retry").status_code, 404)
