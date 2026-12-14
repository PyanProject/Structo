import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Barrier, Event, Thread
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import numpy as np
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from werkzeug.exceptions import HTTPException
from werkzeug.security import generate_password_hash
from werkzeug.serving import make_server

from generation_artifacts import ARTIFACT_TOO_LARGE, MAX_OBJ_BYTES, WORKER_FAILURE_CODE_HEADER, validate_obj
from generation_export import save_obj
from generation_queue import MAX_ATTEMPTS, filename
from generation_worker import WorkerAPI, poll
from structo_db import ArtifactNamespace, AuditEvent, GenerationError, GenerationJob, User, WorkerHeartbeat, db, postgres_url
from translator import TranslationUnavailable, translate_prompt


ROOT = Path(__file__).resolve().parents[1]
OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def write_colored_grid(target):
    """Write connected colored triangles with Shap-E-like decimal vertex records."""
    side = 640
    with target.open("w", encoding="ascii", newline="\n") as stream:
        for row in range(side):
            for col in range(side):
                stream.write(
                    f"v {col / side:.10f} {row / side:.10f} {((row + col) % 5) / 1000:.10f} "
                    "0.125000 0.375000 0.750000\n"
                )
        for row in range(side - 1):
            for col in range(side - 1):
                a = row * side + col + 1
                b = a + side
                stream.write(f"f {a} {a + 1} {b}\nf {a + 1} {b + 1} {b}\n")


@unittest.skipUnless(os.environ.get("STRUCTO_TEST_DATABASE_URL"), "Set STRUCTO_TEST_DATABASE_URL for PostgreSQL 17 tests")
class GenerationQueueTests(unittest.TestCase):
    def setUp(self):
        url = postgres_url("STRUCTO_TEST_DATABASE_URL")
        main = os.environ.get("STRUCTO_DATABASE_URL")
        if not url.database.endswith("_test") or (main and url.database == make_url(main).database):
            self.fail("Use a separate disposable PostgreSQL database with a name ending in _test.")
        schema = "structo_queue_" + token_hex(8)
        engine = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5})
        self.addCleanup(engine.dispose)
        try:
            with engine.begin() as connection:
                self.assertEqual(int(connection.scalar(text("SHOW server_version_num"))) // 10000, 17)
                self.assertFalse(inspect(connection).get_table_names(schema="public"),
                                 "Use an empty disposable database for this test.")
                connection.execute(text(f"CREATE SCHEMA {schema}"))
        except OperationalError:
            self.fail("Could not connect to the disposable PostgreSQL 17 database.")

        def drop_schema():
            with engine.begin() as connection:
                connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))

        self.addCleanup(drop_schema)
        self.worker_token = token_hex(32)
        environment = patch.dict(os.environ, {
            "STRUCTO_DATABASE_URL": os.environ["STRUCTO_TEST_DATABASE_URL"],
            "PGOPTIONS": f"-c search_path={schema}",
            "STRUCTO_SECURE_COOKIES": "",
            "STRUCTO_WORKER_TOKEN": self.worker_token,
        })
        environment.start()
        self.addCleanup(environment.stop)
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
        spec = importlib.util.spec_from_file_location("structo_queue_test_app", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.module = module
        self.app = module.app
        self.request_handler = module.LocalRequestHandler

        @self.app.errorhandler(Exception)
        def surface_unexpected_error(error):
            if isinstance(error, HTTPException):
                return module.request_error(error)
            raise AssertionError(f"Unexpected request failure: {type(error).__name__}") from None

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.app.config.update(TESTING=True, ARTIFACT_ROOT=Path(temporary.name).resolve())
        self.password = token_hex(16)
        with self.app.app_context():
            self.addCleanup(db.engine.dispose)
            for username in ("demo-owner", "demo-other"):
                db.session.add(User(username=username, email=f"{username}@example.invalid",
                                    password=generate_password_hash(self.password, method="pbkdf2:sha256:1000")))
            db.session.commit()
        self.owner = self.sign_in("demo-owner")

    def sign_in(self, username):
        client = self.app.test_client()
        self.assertEqual(client.get("/generate").status_code, 200)
        self.assertEqual(self.user_post(client, "/auth", {
            "action": "login", "username": username, "password": self.password,
        }).status_code, 200)
        return client

    @staticmethod
    def user_post(client, path, body):
        return client.post(path, json=body, headers={"X-CSRF-Token": client.get_cookie("structo_csrf").value})

    def submit(self):
        response = self.user_post(self.owner, "/generate_model", {"prompt": "synthetic blue cube"})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.headers["Location"], response.json["status_url"])
        self.assertEqual(response.json["status"], "queued")
        return response.json

    def worker_post(self, action, job=None, *, failure_code=None, **kwargs):
        headers = {"Authorization": f"Bearer {self.worker_token}"}
        path = "/worker/claim"
        if job is not None:
            headers["X-Structo-Lease"] = job["lease_token"]
            path = f"/worker/jobs/{job['job_id']}/{action}"
        if failure_code is not None:
            headers[WORKER_FAILURE_CODE_HEADER] = failure_code
        return self.app.test_client().post(path, headers=headers, **kwargs)

    def expire(self, job):
        with self.app.app_context(), db.engine.begin() as connection:
            connection.execute(text("SET LOCAL lock_timeout = '2s'"))
            connection.execute(text(
                "UPDATE generation_job SET lease_expires_at = clock_timestamp() - interval '1 second' "
                "WHERE id = :id"
            ), {"id": UUID(job["job_id"])})

    def complete(self, job, content=OBJ):
        return self.worker_post("complete", job, data=content, content_type="model/obj")

    def start_loopback_server(self):
        server = make_server("127.0.0.1", 0, self.app, threaded=True,
                             request_handler=self.request_handler)
        self.addCleanup(server.server_close)
        server_thread = Thread(target=server.serve_forever)
        server_thread.start()
        self.addCleanup(server_thread.join)
        self.addCleanup(server.shutdown)
        return server

    def test_worker_failure_through_crm_retry_to_private_artifact(self):
        runner = self.app.test_cli_runner()
        result = runner.invoke(args=["bootstrap-admin", "--username", "demo-admin",
                                     "--email", "demo-admin@example.invalid"],
                               input=f"{self.password}\n{self.password}\n")
        self.assertEqual(result.exit_code, 0, "Synthetic administrator bootstrap failed.")
        admin = self.sign_in("demo-admin")
        other = self.sign_in("demo-other")
        anonymous = self.app.test_client()
        job = self.submit()
        status_url = job["status_url"]
        job_id = job["job_id"]
        detail_url = f"/admin/jobs/{job_id}"
        retry_url = detail_url + "/retry"
        artifact_name = filename(UUID(job_id))
        port = self.start_loopback_server().server_port
        worker = WorkerAPI(port, self.worker_token)
        self.assertEqual(WorkerAPI(port, token_hex(32)).post("/worker/claim")[0], 401)
        self.assertEqual(anonymous.get(status_url).status_code, 401)
        self.assertEqual(other.get(status_url).status_code, 404)

        def fail_generation(prompt, steps, seed, target, device):
            raise RuntimeError("Intentional synthetic generation failure.")

        def generate_triangle(prompt, steps, seed, target, device):
            target.write_bytes(OBJ)

        with TemporaryDirectory() as staging, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                self.assertEqual(poll(worker, fail_generation, "fake", staging, once=True), 1)
                progress = self.owner.get(status_url).json
                expected = "failed" if attempt == MAX_ATTEMPTS else "queued"
                self.assertEqual((progress["status"], progress["attempts"]), (expected, attempt))
                self.assertNotIn("download_url", progress)
                with self.app.app_context():
                    recorded = GenerationError.query.filter_by(job_id=UUID(job_id), code="worker_failed")
                    self.assertEqual(recorded.count(), attempt)

            self.assertEqual(worker.post("/worker/claim")[0], 204)
            self.assertEqual(self.owner.get(f"/models/{artifact_name}").status_code, 404)
            self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.obj")), [])
            self.assertEqual(other.get(detail_url).status_code, 403)
            sign_in = anonymous.get(detail_url)
            self.assertEqual(sign_in.status_code, 302)
            location = urlsplit(sign_in.headers["Location"])
            self.assertEqual((location.scheme, location.netloc, location.path), ("", "", "/login"))
            self.assertEqual(parse_qs(location.query), {"next": [detail_url]})
            sign_in_page = anonymous.get(sign_in.headers["Location"])
            self.assertEqual(sign_in_page.status_code, 200)
            self.assertIn(f'data-next="{detail_url}"'.encode(), sign_in_page.data)
            self.assertEqual(other.post(retry_url, data={
                "csrf_token": other.get_cookie("structo_csrf").value,
            }).status_code, 403)
            failed = admin.get(detail_url)
            self.assertEqual(failed.status_code, 200)
            self.assertIn('<dt>Статус</dt><dd><span class="badge badge-failed">Ошибка</span></dd>'.encode(),
                          failed.data)
            self.assertIn("Повторить генерацию".encode(), failed.data)

            retried = admin.post(retry_url, data={"csrf_token": admin.get_cookie("structo_csrf").value})
            self.assertEqual(retried.status_code, 303)
            self.assertEqual(retried.headers["Location"], detail_url)
            progress = self.owner.get(status_url).json
            self.assertEqual((progress["status"], progress["attempts"]), ("queued", 0))
            self.assertEqual(poll(worker, generate_triangle, "fake", staging, once=True), 0)
            self.assertEqual(list(Path(staging).iterdir()), [])

        with self.app.app_context():
            db.engine.dispose()
            errors = GenerationError.query.filter_by(job_id=UUID(job_id)).all()
            self.assertEqual([error.code for error in errors], ["worker_failed"] * MAX_ATTEMPTS)
            audit = AuditEvent.query.filter_by(action="crm_job_retried", target_id=job_id).one()
            self.assertEqual(db.session.get(User, audit.user_id).role, "admin")
            self.assertEqual(audit.details, {"previous_attempts": MAX_ATTEMPTS, "last_error": "worker_failed"})

        result = self.owner.get(status_url).json
        self.assertEqual((result["job_id"], result["status"], result["attempts"]), (job_id, "succeeded", 1))
        self.assertEqual(result["filename"], artifact_name)
        for key in ("model_url", "download_url"):
            self.assertEqual(anonymous.get(result[key]).status_code, 401)
            self.assertEqual(other.get(result[key]).status_code, 404)
            with self.owner.get(result[key]) as artifact:
                self.assertEqual((artifact.status_code, artifact.data), (200, OBJ))
                self.assertEqual(artifact.headers["Cache-Control"], "no-store")
        self.assertEqual(other.get(status_url).status_code, 404)
        self.assertEqual(other.get("/user_models").json["models"], [])
        self.assertEqual(self.owner.get(f"/static/models/{artifact_name}").status_code, 404)

        succeeded = admin.get(detail_url)
        self.assertEqual(succeeded.status_code, 200)
        self.assertIn('<dt>Статус</dt><dd><span class="badge badge-succeeded">Успешно</span></dd>'.encode(),
                      succeeded.data)
        dashboard = admin.get("/admin/dashboard")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn("<dt>Успешно</dt><dd>1</dd>".encode(), dashboard.data)
        journal = admin.get("/admin/errors", query_string={"job": job_id, "code": "worker_failed"})
        self.assertEqual(journal.status_code, 200)
        self.assertEqual(journal.data.count(f'href="{detail_url}"'.encode()), MAX_ATTEMPTS)

    def test_http_413_records_terminal_size_failure_and_allows_manual_retry(self):
        runner = self.app.test_cli_runner()
        bootstrap = runner.invoke(args=["bootstrap-admin", "--username", "demo-admin",
                                        "--email", "demo-admin@example.invalid"],
                                  input=f"{self.password}\n{self.password}\n")
        self.assertEqual(bootstrap.exit_code, 0)
        admin = self.sign_in("demo-admin")
        job = self.submit()
        job_id = job["job_id"]
        detail_url = f"/admin/jobs/{job_id}"
        worker = WorkerAPI(self.start_loopback_server().server_port, self.worker_token)

        def fake_shap_e(prompt, steps, seed, target, device):
            target.write_bytes(OBJ)

        with (
            TemporaryDirectory() as staging, patch.object(self.module, "MAX_OBJ_BYTES", len(OBJ) - 1),
            redirect_stdout(StringIO()), redirect_stderr(StringIO()) as log,
        ):
            self.assertEqual(poll(worker, fake_shap_e, "fake", staging, once=True), 1)
            self.assertIn("Result delivery was rejected (artifact_too_large).", log.getvalue())
            self.assertEqual(list(Path(staging).iterdir()), [])

        progress = self.owner.get(job["status_url"]).json
        self.assertEqual((progress["status"], progress["attempts"], progress["error_code"]),
                         ("failed", 1, ARTIFACT_TOO_LARGE))
        self.assertNotIn("download_url", progress)
        self.assertEqual(self.owner.get("/generation_current").json, {"active": False, "job": progress})
        self.assertEqual(self.worker_post("claim").status_code, 204)
        self.assertEqual(self.owner.get(f"/models/{filename(UUID(job_id))}").status_code, 404)
        self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.*")), [])
        with self.app.app_context():
            row = db.session.get(GenerationJob, UUID(job_id))
            self.assertIsNone(row.lease_token)
            self.assertIsNone(row.lease_expires_at)
            self.assertEqual(row.finished_at, row.last_error_at)
            errors = GenerationError.query.filter_by(job_id=row.id).all()
            self.assertEqual([(error.code, error.occurred_at) for error in errors],
                             [(ARTIFACT_TOO_LARGE, row.finished_at)])

        self.assertIn("Размер OBJ превысил 64 МиБ.".encode(), admin.get(detail_url).data)
        journal = admin.get("/admin/errors", query_string={"job": job_id, "code": ARTIFACT_TOO_LARGE})
        self.assertEqual(journal.status_code, 200)
        self.assertIn(b'value="artifact_too_large" selected', journal.data)
        self.assertIn('data-code="artifact_too_large">Превышен размер OBJ'.encode(), journal.data)
        self.assertEqual(journal.data.count(f'href="{detail_url}"'.encode()), 1)
        general = admin.get("/admin/errors", query_string={"job": job_id, "code": "worker_failed"})
        self.assertNotIn(f'href="{detail_url}"'.encode(), general.data)

        new_job = self.submit()
        claim = self.worker_post("claim").json
        self.assertEqual(claim["job_id"], new_job["job_id"])
        self.assertEqual(self.complete(claim).status_code, 204)
        response = admin.post(detail_url + "/retry", data={"csrf_token": admin.get_cookie("structo_csrf").value})
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.owner.get(job["status_url"]).json["status"], "queued")
        self.assertNotIn("error_code", self.owner.get(job["status_url"]).json)
        claim = self.worker_post("claim").json
        self.assertEqual((claim["job_id"], claim["attempt"]), (job_id, 1))
        self.assertEqual(self.complete(claim).status_code, 204)
        self.assertEqual(self.owner.get(job["status_url"]).json["status"], "succeeded")
        with self.app.app_context():
            self.assertEqual(GenerationError.query.filter_by(job_id=UUID(job_id)).count(), 1)

    def test_failure_reason_requires_allowlisted_code_and_live_lease(self):
        job = self.submit()
        claim = self.worker_post("claim").json
        for reason in ("", "arbitrary_error", "lease_expired", "worker_failed"):
            with self.subTest(reason=reason):
                self.assertEqual(self.worker_post("fail", claim, failure_code=reason).status_code, 400)
        self.assertEqual(self.owner.get(job["status_url"]).json["status"], "running")
        self.expire(claim)
        self.assertEqual(self.worker_post("fail", claim, failure_code=ARTIFACT_TOO_LARGE).status_code, 409)
        with self.app.app_context():
            self.assertEqual(GenerationError.query.filter_by(job_id=UUID(job["job_id"])).count(), 0)

    def test_concurrent_claim_assigns_only_one_job(self):
        first = self.submit()
        other = self.sign_in("demo-other")
        submitted = self.user_post(other, "/generate_model", {"prompt": "Synthetic other model"})
        self.assertEqual(submitted.status_code, 202)
        second = submitted.json
        start = Barrier(8)

        def claim():
            start.wait(timeout=10)
            return self.worker_post("claim")

        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(lambda _: claim(), range(8)))
        self.assertEqual(sorted(response.status_code for response in claims), [200] + [204] * 7)
        winner = next(response.json for response in claims if response.status_code == 200)
        self.assertEqual(winner["job_id"], first["job_id"])
        self.assertEqual(self.owner.get(first["status_url"]).json["status"], "running")
        self.assertEqual(other.get(second["status_url"]).json["status"], "queued")
        self.assertEqual(self.complete(winner).status_code, 204)
        self.assertEqual(self.worker_post("claim").json["job_id"], second["job_id"])

    def test_owner_limit_covers_active_states_and_legacy_queue(self):
        first = self.submit()
        post = lambda: self.user_post(self.owner, "/generate_model", {"prompt": "Synthetic second model"})

        def blocked(job_id):
            response = post()
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json["code"], "active_job_exists")
            self.assertEqual(response.json["job"]["job_id"], job_id)

        blocked(first["job_id"])
        with self.app.app_context():
            original = db.session.get(GenerationJob, UUID(first["job_id"]))
            legacy = GenerationJob(owner_id=original.owner_id, prompt="Pre-limit queued job")
            db.session.add(legacy)
            db.session.flush()
            legacy_id = str(legacy.id)
            db.session.commit()
        claim = self.worker_post("claim").json
        blocked(first["job_id"])
        self.expire(claim)
        blocked(first["job_id"])
        claim = self.worker_post("claim").json
        self.assertEqual(self.worker_post("fail", claim).status_code, 204)
        blocked(first["job_id"])
        claim = self.worker_post("claim").json
        self.assertEqual(self.complete(claim).status_code, 204)
        blocked(legacy_id)
        for _ in range(MAX_ATTEMPTS):
            claim = self.worker_post("claim").json
            self.assertEqual(claim["job_id"], legacy_id)
            self.assertEqual(self.worker_post("fail", claim).status_code, 204)
        current = self.owner.get('/generation_current').json
        self.assertEqual((current['active'], current['job']['status']), (False, 'failed'))
        self.assertEqual(post().status_code, 202)

    def parallel_owner_clients(self, count):
        clients = [self.app.test_client() for _ in range(count)]
        for client in clients:
            for name in ('structo_csrf', self.app.config['SESSION_COOKIE_NAME']):
                client.set_cookie(name, self.owner.get_cookie(name).value)
        return clients

    def test_concurrent_same_owner_submissions_create_one_active_job(self):
        clients = self.parallel_owner_clients(6)
        barrier = Barrier(len(clients), timeout=10)

        def submit(client):
            barrier.wait()
            return self.user_post(client, '/generate_model', {'prompt': 'Concurrent request'})

        with ThreadPoolExecutor(max_workers=len(clients)) as pool:
            results = list(pool.map(submit, clients))
        self.assertEqual(sorted(r.status_code for r in results), [202, 409, 409, 409, 409, 409])
        self.assertEqual(len({(r.json.get('job') or r.json)['job_id'] for r in results}), 1)
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.count(), 1)

    def test_concurrent_completion_and_new_submission_preserve_active_limit(self):
        first = self.submit()
        worker_job = self.worker_post('claim').json
        barrier = Barrier(2, timeout=10)

        def run(action):
            barrier.wait()
            return action()

        def submit():
            return self.user_post(self.owner, '/generate_model', {'prompt': 'After completion'})

        with ThreadPoolExecutor(max_workers=2) as pool:
            completed = pool.submit(run, lambda: self.complete(worker_job))
            successor = pool.submit(run, submit)
            self.assertEqual(completed.result(timeout=15).status_code, 204)
            response = successor.result(timeout=15)
        self.assertIn(response.status_code, (202, 409))
        if response.status_code == 409:
            self.assertEqual(response.json['code'], 'active_job_exists')
            self.assertEqual(submit().status_code, 202)
        self.assertEqual(self.owner.get(first['status_url']).json['status'], 'succeeded')
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.filter_by(state='queued').count(), 1)

    def test_idempotent_submission_replays_after_completion_and_is_owner_scoped(self):
        def submit(client, prompt, key='same-key'):
            return client.post('/generate_model', json={'prompt': prompt}, headers={
                'X-CSRF-Token': client.get_cookie('structo_csrf').value, 'Idempotency-Key': key,
            })

        first = submit(self.owner, 'Same prompt')
        self.assertEqual(first.status_code, 202)
        self.assertEqual(submit(self.owner, 'Same prompt').json, first.json)
        changed = submit(self.owner, 'Different prompt')
        self.assertEqual((changed.status_code, changed.json['code']), (409, 'idempotency_key_conflict'))
        self.assertEqual(submit(self.owner, 'Same prompt', 'bad key').status_code, 400)
        self.assertEqual(self.complete(self.worker_post('claim').json).status_code, 204)
        replay = submit(self.owner, 'Same prompt')
        self.assertEqual((replay.status_code, replay.json['job_id'], replay.json['status']),
                         (202, first.json['job_id'], 'succeeded'))
        current = self.owner.get('/generation_current').json
        self.assertFalse(current['active'])
        self.assertEqual(current['job']['job_id'], first.json['job_id'])
        other = self.sign_in('demo-other')
        self.assertIsNone(other.get('/generation_current').json['job'])
        independent = submit(other, 'Same prompt')
        self.assertEqual(independent.status_code, 202)
        self.assertNotEqual(independent.json['job_id'], first.json['job_id'])
        self.assertEqual(self.app.test_client().get('/generation_current').status_code, 401)
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.count(), 2)

    def test_local_translation_precedes_enqueue_and_history_keeps_original(self):
        examples = {"синий куб": "blue cube", "красный robot": "red robot"}

        class FakeSource:
            def encode(self, value, *, out_type):
                return [value]

        class FakeModel:
            def translate_batch(self, batch, **options):
                (prompt, eos), = batch
                if eos != "</s>":
                    raise AssertionError("Missing end token")
                return [SimpleNamespace(hypotheses=[[examples[prompt]]])]

        class FakeTarget:
            def decode(self, tokens):
                return tokens[0]

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model").mkdir()
            (root / "source.spm").touch()
            (root / "target.spm").touch()
            with patch.dict(os.environ, {"STRUCTO_TRANSLATION_MODEL": str(root)}), patch(
                "translator.load_model", return_value=(FakeModel(), FakeSource(), FakeTarget())
            ) as load:
                for original, translated in examples.items():
                    submitted = self.user_post(self.owner, "/generate_model", {"prompt": original})
                    self.assertEqual(submitted.status_code, 202)
                    job = submitted.json
                    claim = self.worker_post("claim").json
                    self.assertEqual(claim["prompt"], translated)
                    self.assertEqual(self.complete(claim).status_code, 204)
                    self.assertEqual(self.owner.get(job["status_url"]).json["prompt"], original)
                    history = self.owner.get("/user_models").json["models"]
                    self.assertIn(original, [entry["prompt"] for entry in history])
                self.assertEqual(load.call_count, len(examples))
                with patch("socket.getaddrinfo", side_effect=AssertionError("Translation attempted DNS")), patch(
                    "socket.socket.connect", side_effect=AssertionError("Translation attempted a socket connection")
                ):
                    self.assertEqual(translate_prompt("красный robot", str(root)), "red robot")
                    with self.assertRaises(TranslationUnavailable):
                        translate_prompt("куб", "//invalid.example/model")
        with patch.dict(os.environ, {"STRUCTO_TRANSLATION_MODEL": ""}):
            rejected = self.user_post(self.owner, "/generate_model", {"prompt": "куб"})
            self.assertEqual(rejected.status_code, 503)
            self.assertIn("английском", rejected.json["message"])
            self.assertEqual(self.worker_post("claim").status_code, 204)
            self.submit()
            self.assertEqual(self.worker_post("claim").json["prompt"], "synthetic blue cube")

    def test_heartbeat_expiry_and_bounded_retries(self):
        job = self.submit()
        claim = self.worker_post("claim").json
        with self.app.app_context(), db.engine.begin() as connection:
            connection.execute(text(
                "UPDATE generation_job SET lease_expires_at = clock_timestamp() + interval '10 seconds'"
            ))
        self.assertEqual(self.worker_post("heartbeat", claim).status_code, 204)
        with self.app.app_context(), db.engine.connect() as connection:
            self.assertTrue(connection.scalar(text(
                "SELECT lease_expires_at > clock_timestamp() + interval '10 seconds' FROM generation_job"
            )))
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.assertEqual(claim["attempt"], attempt)
            self.expire(claim)
            self.assertEqual(self.worker_post("heartbeat", claim).status_code, 409)
            if attempt < MAX_ATTEMPTS:
                replacement = self.worker_post("claim").json
                self.assertEqual(replacement["job_id"], job["job_id"])
                self.assertTrue(replacement["lease_token"] != claim["lease_token"], "Lease token was reused.")
                self.assertEqual(self.complete(claim).status_code, 409)
                claim = replacement
        result = self.owner.get(job["status_url"]).json
        self.assertEqual((result["status"], result["attempts"]), ("failed", MAX_ATTEMPTS))
        self.assertEqual(self.worker_post("claim").status_code, 204)
        self.assertEqual(self.complete(claim).status_code, 409)

    def test_owner_access_and_idempotent_artifact_completion(self):
        anonymous = self.app.test_client()
        anonymous.get("/generate")
        self.assertEqual(self.user_post(anonymous, "/generate_model", {"prompt": "synthetic"}).status_code, 401)
        self.assertEqual(self.owner.post("/generate_model", json={"prompt": "synthetic"}).status_code, 403)
        self.assertEqual(self.user_post(self.owner, "/generate_model", {"prompt": "\u0000"}).status_code, 400)
        self.assertEqual(self.user_post(self.owner, "/worker/claim", {}).status_code, 401)
        job = self.submit()
        other = self.sign_in("demo-other")
        self.assertEqual(anonymous.get(job["status_url"]).status_code, 401)
        self.assertEqual(other.get(job["status_url"]).status_code, 404)
        claim = self.worker_post("claim").json
        name = filename(UUID(job["job_id"]))
        with self.app.app_context():
            namespace = db.session.get(ArtifactNamespace, 1).token
            owner_id = User.query.filter_by(username="demo-owner").one().id
        directory = self.app.config["ARTIFACT_ROOT"] / namespace / str(owner_id)
        directory.mkdir(parents=True)
        (directory / name).write_bytes(b"synthetic orphan")
        self.assertEqual(self.owner.get(f"/models/{name}").status_code, 404)
        self.assertEqual(self.owner.get("/user_models").json["models"], [])
        self.assertEqual(self.complete(claim).status_code, 204)
        path = directory / name
        original_info = path.stat()
        with self.app.app_context(), db.engine.begin() as connection:
            connection.execute(text("UPDATE worker_heartbeat SET last_seen_at = clock_timestamp() - interval '1 minute'"))
            previous = connection.scalar(text("SELECT last_seen_at FROM worker_heartbeat"))
        with self.app.app_context():
            initial_result = db.session.get(GenerationJob, UUID(job["job_id"])).finished_at
            initial_events = GenerationError.query.count(), AuditEvent.query.count()
        self.assertEqual(self.complete(claim, OBJ + b"# ignored retry\n").status_code, 204)
        with self.app.app_context():
            received = db.session.get(WorkerHeartbeat, 1).last_seen_at
            self.assertGreater(received, previous)
        self.assertEqual(self.complete({**claim, "lease_token": str(UUID(int=0))}).status_code, 409)
        self.assertEqual(self.complete({**claim, "lease_token": "invalid"}).status_code, 409)
        self.assertEqual(self.complete(claim, b"invalid replay").status_code, 400)
        with self.app.app_context():
            self.assertEqual(db.session.get(WorkerHeartbeat, 1).last_seen_at, received)
            self.assertEqual(db.session.get(GenerationJob, UUID(job["job_id"])).finished_at, initial_result)
            self.assertEqual((GenerationError.query.count(), AuditEvent.query.count()), initial_events)
        self.assertEqual(list(directory.iterdir()), [path])
        self.assertEqual(path.stat().st_mtime_ns, original_info.st_mtime_ns)
        self.assertEqual(path.read_bytes(), OBJ)
        result = self.owner.get(job["status_url"]).json
        self.assertEqual(result["status"], "succeeded")
        for url, anonymous_status in (
            (result["model_url"], 401),
            (result["download_url"], 401),
            (f"/view_model?filename={name}", 302),
        ):
            self.assertEqual(anonymous.get(url).status_code, anonymous_status)
            self.assertEqual(other.get(url).status_code, 404)
        with self.owner.get(result["model_url"]) as artifact:
            self.assertEqual(artifact.status_code, 200)
            self.assertEqual(artifact.data, OBJ)
            self.assertEqual(artifact.headers["Cache-Control"], "no-store")
        self.assertEqual(self.owner.get(f"/static/models/{name}").status_code, 404)
        self.assertEqual(self.user_post(other, f"/api/convert/{name}", {"format": "stl"}).status_code, 404)
        self.assertEqual(self.user_post(self.owner, f"/api/convert/{name}", {"format": "stl"}).status_code, 200)

    def test_history_groups_formats_by_generation_and_keeps_unlinked_files(self):
        first = self.submit()
        self.assertEqual(self.complete(self.worker_post("claim").json).status_code, 204)
        second = self.submit()
        self.assertEqual(self.complete(self.worker_post("claim").json).status_code, 204)
        pending = self.submit()
        first_name = filename(UUID(first["job_id"]))
        pending_name = filename(UUID(pending["job_id"]))
        with self.app.app_context():
            directory = self.module.user_artifact_directory(User.query.filter_by(username="demo-owner").one())
            expected_date = db.session.get(GenerationJob, UUID(first["job_id"])).finished_at.isoformat()

        for fmt in ("obj", "stl", "stl"):
            result = self.user_post(self.owner, f"/api/convert/{first_name}", {"format": fmt})
            self.assertEqual(result.status_code, 200)
            with self.owner.get(result.json["url"]) as response:
                self.assertEqual(response.status_code, 200)

        (directory / pending_name).write_bytes(OBJ)
        (directory / "_legacy.obj").write_bytes(OBJ)
        (directory / "converted" / "unknown_obj.obj").write_bytes(OBJ)
        reserved = "job-6d3b2200-6600-4000-8000-000000000001.obj"
        (directory / reserved).write_bytes(OBJ)
        self.assertEqual(self.owner.get(f"/models/{reserved}").status_code, 404)
        self.assertEqual(self.owner.get(f"/download_model/{pending_name}").status_code, 404)

        history = {model["id"]: model for model in self.owner.get("/user_models").json["models"]}
        self.assertEqual(set(history), {first["job_id"], second["job_id"], "obj:_legacy.obj",
                                        "converted:unknown_obj.obj"})
        first_card = history[first["job_id"]]
        self.assertEqual(first_card["prompt"], history[second["job_id"]]["prompt"])
        self.assertEqual(first_card["created_at"], expected_date)
        self.assertEqual([entry["extension"] for entry in first_card["formats"]], [".obj", ".stl"])
        self.assertEqual(history[second["job_id"]]["formats"], [])
        for path in (history["obj:_legacy.obj"]["view_url"], history["obj:_legacy.obj"]["model_url"],
                     history["converted:unknown_obj.obj"]["download_url"]):
            with self.owner.get(path) as response:
                self.assertEqual(response.status_code, 200)
        other = self.sign_in("demo-other")
        self.assertEqual(other.get("/user_models").json["models"], [])
        self.assertEqual(other.get(first_card["model_url"]).status_code, 404)

    def test_worker_failure_requeues_and_eventually_fails(self):
        job = self.submit()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            lease = self.worker_post("claim").json
            self.assertEqual(lease["attempt"], attempt)
            self.assertEqual(self.worker_post("fail", lease).status_code, 204)
            self.assertEqual(self.worker_post("fail", lease).status_code, 409)
            expected = "failed" if attempt == MAX_ATTEMPTS else "queued"
            self.assertEqual(self.owner.get(job["status_url"]).json["status"], expected)

    def test_large_colored_mesh_through_worker_and_download(self):
        job = self.submit()
        server = self.start_loopback_server()
        worker = WorkerAPI(server.server_port, self.worker_token)
        expected = {}

        def fake_shap_e(prompt, steps, seed, target, device):
            write_colored_grid(target)
            expected["size"] = target.stat().st_size
            with target.open("rb") as stream:
                expected["digest"] = hashlib.file_digest(stream, "sha256").digest()

        with TemporaryDirectory() as staging:
            self.assertEqual(poll(worker, fake_shap_e, "fake", staging, once=True), 0)
        self.assertGreater(expected["size"], 32 * 1024 * 1024)
        self.assertLessEqual(expected["size"], MAX_OBJ_BYTES)
        result = self.owner.get(job["status_url"]).json
        self.assertEqual((result["status"], result["attempts"]), ("succeeded", 1))
        for key in ("model_url", "download_url"):
            with self.owner.get(result[key]) as artifact:
                self.assertEqual(artifact.status_code, 200)
                self.assertEqual(artifact.content_length, expected["size"])
                digest = hashlib.sha256()
                for chunk in artifact.response:
                    digest.update(chunk)
                self.assertEqual(digest.digest(), expected["digest"])
        self.assertEqual(self.owner.get("/view_model", query_string={"filename": result["filename"]}).status_code, 200)
        self.assert_large_mesh_view_budget(server.server_port, result["filename"])

    def assert_large_mesh_view_budget(self, port, filename):
        from playwright.sync_api import sync_playwright

        origin = f"http://127.0.0.1:{port}"
        session_cookie = self.owner.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
        view_seconds = 30
        view_memory_bytes = 256 * 1024 * 1024
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"),
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                context = browser.new_context(service_workers="block")
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(origin + "/") else route.abort()
                ))
                context.add_cookies([{"name": session_cookie.key, "value": session_cookie.value, "url": origin}])
                page = context.new_page()
                devtools = context.new_cdp_session(page)
                peak_bytes = 0
                started = perf_counter()
                response = page.goto(origin + "/view_model?filename=" + filename, wait_until="domcontentloaded",
                                     timeout=view_seconds * 1000)
                self.assertEqual(response.status, 200)
                self.assertEqual(response.url, origin + "/view_model?filename=" + filename)
                triangles = 0
                while perf_counter() - started < view_seconds:
                    heap = devtools.send("Runtime.getHeapUsage")
                    peak_bytes = max(peak_bytes, heap["usedSize"] + heap["backingStorageSize"])
                    triangles = page.evaluate("renderer?.info.render.triangles || 0")
                    if triangles:
                        break
                    page.wait_for_timeout(50)
                elapsed = perf_counter() - started
                measurement = f"Large OBJ first rendered frame: {elapsed:.2f} s, sampled JS heap and backing storage: {peak_bytes / (1024 ** 2):.1f} MiB"
                print(measurement)
                self.assertEqual(triangles, 2 * 639 ** 2, measurement)
                self.assertLess(elapsed, view_seconds, measurement)
                self.assertLessEqual(peak_bytes, view_memory_bytes, measurement)
            finally:
                browser.close()

    def test_completion_stream_limit_and_one_byte_over(self):
        job = self.submit()
        claim = self.worker_post("claim").json
        comment = b"#" + b" " * 1022 + b"\n"
        lines, tail = divmod(MAX_OBJ_BYTES - len(OBJ), len(comment))
        with TemporaryFile() as body:
            body.write(OBJ)
            for _ in range(lines):
                body.write(comment)
            body.write(comment[:tail] + b" ")
            def submit_stream():
                body.seek(0)
                return self.worker_post("complete", claim, input_stream=body, content_type="model/obj",
                                        environ_overrides={"wsgi.input_terminated": True, "CONTENT_LENGTH": ""})

            self.assertEqual(submit_stream().status_code, 413)
            root = self.app.config["ARTIFACT_ROOT"]
            self.assertEqual(list(root.rglob("*.tmp")), [])
            self.assertEqual(list(root.rglob("*.obj")), [])
            self.assertEqual(self.owner.get(job["status_url"]).json["status"], "running")
            body.truncate(MAX_OBJ_BYTES)
            self.assertEqual(submit_stream().status_code, 204)
        result = self.owner.get(job["status_url"]).json
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.owner.head(result["download_url"]).content_length, MAX_OBJ_BYTES)

    def test_api_rejects_invalid_obj_before_publishing(self):
        job = self.submit()
        claim = self.worker_post("claim").json
        for invalid in (
            b"not an OBJ",
            OBJ.replace(b"1 2 3", b"1 2 9"),
            OBJ + b"mtllib external.mtl\n",
            b"v 0 0 0\nv 1 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        ):
            self.assertEqual(self.complete(claim, invalid).status_code, 400)
            self.assertEqual(self.owner.get(job["status_url"]).json["status"], "running")
            self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.obj")), [])
            self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.tmp")), [])
        self.assertEqual(self.complete(claim, OBJ + b"v 2 0 0\nf 1 2 4\n").status_code, 204)

    def test_completion_remains_fenced_if_lease_changes_during_validation(self):
        job = self.submit()
        claim = self.worker_post("claim").json
        replacements = []

        def reassign_during_validation(stream):
            validate_obj(stream)
            self.expire(claim)
            replacements.append(self.worker_post("claim").json)

        with patch.object(self.module, "validate_obj", side_effect=reassign_during_validation):
            self.assertEqual(self.complete(claim).status_code, 409)
        self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.tmp")), [])
        self.assertEqual(list(self.app.config["ARTIFACT_ROOT"].rglob("*.obj")), [])
        self.assertEqual(replacements[0]["job_id"], job["job_id"])
        self.assertEqual(self.complete(replacements[0]).status_code, 204)

    def test_browser_tracks_explicit_fake_worker_and_downloads(self):
        try:
            from playwright.sync_api import expect, sync_playwright
        except ImportError:
            self.skipTest("Install Playwright in the web environment for the fake-worker browser check.")

        server = self.start_loopback_server()
        origin = f"http://127.0.0.1:{server.server_port}"
        release = Event()
        colored_obj = b"v 0 0 0 1 0 0\nv 1 0 0 0 0.5 0\nv 0 1 0 0 0 1\nf 1 2 3\n"

        def fake_shap_e(prompt, steps, seed, target, device):
            self.assertEqual((prompt, steps, seed, device), ("synthetic blue cube", 24, 42, "fake"))
            if not release.wait(30):
                raise TimeoutError("Browser did not release the explicit fake worker.")
            mesh = SimpleNamespace(verts=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
                                   faces=np.array([[0, 1, 2]]), has_vertex_colors=lambda: True,
                                   vertex_channels={"R": [1, 0, 0], "G": [0, 0.5, 0], "B": [0, 0, 1]})
            save_obj(mesh, target)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            context = browser.new_context(service_workers="block")
            context.route("**/*", lambda route: (
                route.continue_() if route.request.url.startswith(origin + "/") else route.abort()
            ))
            page = context.new_page()
            page.goto(origin + "/generate")
            page.locator("#account-link").click()
            page.locator("#login-username").fill("demo-owner")
            page.locator("#login-password").fill(self.password)
            with page.expect_navigation():
                page.locator("#login-button").click()

            account_menu = page.locator("#account-link")
            account_menu.hover()
            account_menu.click()
            expect(account_menu).to_have_attribute("aria-expanded", "true")
            page.locator("#profile-button").hover()
            expect(account_menu).to_have_attribute("aria-expanded", "true")
            page.keyboard.press("Escape")
            expect(account_menu).to_have_attribute("aria-expanded", "false")
            expect(account_menu).to_be_focused()

            page.locator("#search-input").fill("synthetic blue cube")
            with page.expect_response(lambda response: response.url == origin + "/generate_model") as submitted:
                page.locator("#generate-button").click()
            self.assertEqual(submitted.value.status, 202)
            job = submitted.value.json()
            progress = page.locator("#progress-text[role='status']")
            expect(progress).to_contain_text("Ожидание в очереди")
            expect(page.locator("#saved-generation-jobs, #pause-generation, #resume-generation")).to_have_count(0)
            expect(page.locator("#generate-button")).to_be_disabled()
            expect(page.locator("#search-input")).to_be_disabled()
            expect(page.locator("body")).not_to_contain_text(job["job_id"])
            peer = context.new_page()
            peer.goto(origin + "/generate")
            expect(peer.locator("#progress-text")).to_have_text("Ожидание в очереди…")
            expect(peer.locator("#generate-button")).to_be_disabled()
            with ThreadPoolExecutor(max_workers=1) as pool, TemporaryDirectory() as staging:
                fake_worker = pool.submit(poll, WorkerAPI(server.server_port, self.worker_token),
                                          fake_shap_e, "fake", staging, True)
                try:
                    expect(peer.locator("#progress-text")).to_contain_text("Создание модели")
                    page.close()
                    page = context.new_page()
                    progress = page.locator("#progress-text[role='status']")
                    current_path = origin + '/generation_current'
                    page.route(current_path, lambda route: route.fulfill(status=503, body='Temporary failure'), times=1)
                    page.goto(origin + '/generate')
                    expect(progress).to_contain_text('Нет связи')
                    expect(progress).to_contain_text("Создание модели")
                    with page.expect_response(lambda response: response.url == current_path):
                        page.reload()
                    expect(progress).to_contain_text("Создание модели")
                finally:
                    release.set()
                self.assertEqual(fake_worker.result(timeout=30), 0)
            expect(progress).to_be_hidden()
            expect(page.locator("#download-button")).to_be_visible(timeout=15000)
            expect(page.locator('#generate-button')).to_be_enabled()
            result = self.owner.get(job["status_url"]).json
            with page.expect_response(lambda response: response.url.startswith(origin + result["model_url"] + "?t=")):
                page.locator("#refresh-button").click()
            expect(page.locator("#model-load-status")).to_have_text("Модель готова.")
            with self.owner.get(result["download_url"]) as response:
                self.assertEqual(response.data, colored_obj)
                self.assertIn("attachment", response.headers["Content-Disposition"])
            page.locator("#download-button").click()
            expect(page.locator('#formats-container input[value="obj"]')).to_be_focused()
            page.keyboard.press("ArrowDown")
            expect(page.locator('#formats-container input[value="stl"]')).to_be_checked()
            with page.expect_download() as downloaded:
                page.locator('#format-select-form button[type="submit"]').click()
            self.assertEqual(downloaded.value.suggested_filename, result["filename"][:-4] + "_stl.stl")

            reopened = context.new_page()
            reopened.goto(origin + '/generate')
            expect(reopened.locator('#model-load-status')).to_have_text('Модель готова.')
            expect(reopened.locator('#generate-button')).to_be_enabled()
            self.assertTrue(any(item['id'] == job['job_id'] for item in self.owner.get('/user_models').json['models']))

            full_view = context.new_page()
            full_view.set_viewport_size({"width": 420, "height": 800})
            page_errors = []
            full_view.on("pageerror", lambda error: page_errors.append(error))
            full_view.goto(origin + "/view_model?filename=" + result["filename"])
            status = full_view.locator("#model-load-status")
            expect(status).to_have_text("Модель загружена.")
            instructions = full_view.locator(".viewer-controls p")
            expect(instructions).to_be_hidden()
            full_view.locator(".viewer-help summary").click()
            expect(instructions).to_be_visible()
            for instruction in ("вращает", "масштаб", "перемещает"):
                expect(instructions).to_contain_text(instruction)
            # Inspect the camera that actually draws the model and move it out of frame.
            full_view.evaluate("""() => new Promise(resolve => {
                const render = renderer.render;
                renderer.render = function (scene, camera) {
                    renderer.render = render;
                    render.call(this, scene, camera);
                    const mesh = scene.getObjectByProperty('type', 'Mesh');
                    const { min, max } = new THREE.Box3().setFromObject(mesh);
                    window.modelFrameFits = () => {
                        camera.updateMatrixWorld();
                        const corners = [min.x, max.x].flatMap(x =>
                            [min.y, max.y].flatMap(y =>
                                [min.z, max.z].map(z => new THREE.Vector3(x, y, z))));
                        return camera.aspect === renderer.domElement.width / renderer.domElement.height
                            && corners.every(corner => corner.project(camera).toArray()
                                .every(value => Math.abs(value) <= 1));
                    };
                    camera.position.x += 100;
                    resolve();
                };
            })""")
            self.assertFalse(full_view.evaluate("window.modelFrameFits()"))
            full_view.locator("#reset-camera").click()
            self.assertTrue(full_view.evaluate("window.modelFrameFits()"))
            with full_view.expect_response(
                lambda response: response.url.startswith(origin + result["model_url"] + "?t=")
            ) as refreshed:
                full_view.get_by_role("button", name="Перезагрузить модель").click()
            self.assertEqual(refreshed.value.status, 200)
            expect(status).to_have_text("Модель загружена.")
            self.assertEqual(page_errors, [])
            browser.close()
