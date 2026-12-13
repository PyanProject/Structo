import importlib.util
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from secrets import token_hex
from socket import create_connection
import tempfile
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import patch
from uuid import uuid4

from flask import Flask
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.engine import URL
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.serving import make_server

with (
    patch("structo_db.postgres_url", return_value=URL.create("sqlite")),
    patch.dict(os.environ, {"STRUCTO_SECRET_KEY": "", "STRUCTO_SECURE_COOKIES": ""}),
):
    from app import (
        AUTH_LIMIT, AUTH_WINDOW_SECONDS, ArtifactNamespace, DownloadedFile, LocalRequestHandler, User, active_sessions, app,
        auth_attempts, db,
    )

from structo_db import GenerationJob, WorkerHeartbeat


# SQLite's in-memory test connection is shared through request teardown.
memory_request_lock = Lock()
original_wsgi_app = app.wsgi_app


def serialized_test_wsgi_app(environ, start_response):
    with memory_request_lock:
        return original_wsgi_app(environ, start_response)


app.wsgi_app = serialized_test_wsgi_app


def init_local_db(statement_time=None):
    db.create_all()
    table = ArtifactNamespace.__table__
    statement = insert(table).values(id=1, token=token_hex(16)).on_conflict_do_nothing(
        index_elements=[table.c.id],
    )
    with db.engine.begin() as connection:
        # This HTTP fixture has no PostgreSQL server clock. Lease behavior is
        # exercised separately by the queue tests on PostgreSQL.
        def db_clock():
            return (statement_time or datetime.now(timezone.utc).replace(tzinfo=None)).isoformat(" ", "microseconds")

        for function in ("statement_timestamp", "clock_timestamp"):
            connection.connection.driver_connection.create_function(function, 0, db_clock)
        connection.execute(statement)


OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
PASSWORD = "synthetic-password"
MODEL = "demo.obj"


class SecureBaselineTests(unittest.TestCase):
    status_time = datetime(2026, 12, 9, 12)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "artifacts"
        config = patch.dict(app.config, {"ARTIFACT_ROOT": self.root, "TESTING": True})
        config.start()
        self.addCleanup(config.stop)
        self.addCleanup(auth_attempts.clear)
        self.addCleanup(active_sessions.clear)
        with app.app_context():
            self.assertEqual(db.engine.url.database, None)
            init_local_db(self.status_time)
            self.addCleanup(self.drop_db)
            for username in ("demo-owner", "demo-other"):
                db.session.add(User(
                    username=username,
                    email=f"{username}@example.invalid",
                    password=generate_password_hash(PASSWORD, method="pbkdf2:sha256:1000"),
                ))
            db.session.commit()
            self.owner_id = User.query.filter_by(username="demo-owner").one().id
        self.client = app.test_client()

    def test_worker_status_and_enqueue_without_heartbeat(self):
        response = self.client.get("/check_generator_status")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/json")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(response.json, {"status": "offline", "heartbeat": "missing"})
        self.login()
        submitted = self.post("/generate_model", {"prompt": "Synthetic blue cube"})
        self.assertEqual(submitted.status_code, 202)
        self.assertTrue(submitted.json["success"])
        self.assertEqual(submitted.json["status"], "queued")
        self.assertEqual(submitted.json["status_url"], f"/generation_progress/{submitted.json['job_id']}")
        self.assertEqual(submitted.headers["Location"], submitted.json["status_url"])
        with app.app_context():
            self.assertEqual(GenerationJob.query.one().state, "queued")

    def test_worker_status_requires_fresh_heartbeat_and_live_lease(self):
        for age, lease_remaining, expected in (
            (59, 0, {"status": "available", "heartbeat": "fresh"}),
            (59, 1, {"status": "busy", "heartbeat": "fresh"}),
            (60, 1, {"status": "offline", "heartbeat": "stale"}),
            (61, 0, {"status": "offline", "heartbeat": "stale"}),
        ):
            with self.subTest(age=age, lease_remaining=lease_remaining), app.app_context():
                db.session.merge(WorkerHeartbeat(id=1, last_seen_at=self.status_time - timedelta(seconds=age)))
                job = GenerationJob.query.one_or_none()
                if job is None:
                    job = GenerationJob(owner_id=self.owner_id, prompt="Synthetic cube", state="running",
                                        lease_token=uuid4(), attempts=1)
                    db.session.add(job)
                job.lease_expires_at = self.status_time + timedelta(seconds=lease_remaining)
                db.session.commit()
                response = self.client.get("/check_generator_status")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json, expected)
                self.assertEqual(job.state, "running")

    @staticmethod
    def drop_db():
        with app.app_context():
            db.drop_all()

    def post(self, path, data=None, *, client=None, token=None, headers=None):
        client = client or self.client
        if token is None:
            cookie = client.get_cookie("structo_csrf")
            if cookie is None:
                self.assertEqual(client.get("/generate").status_code, 200)
                cookie = client.get_cookie("structo_csrf")
            token = cookie.value
        return client.post(path, json=data, headers={"X-CSRF-Token": token, **(headers or {})})

    def login(self, username="demo-owner", *, client=None, remember=False):
        result = self.post("/auth", {
            "action": "login", "username": username, "password": PASSWORD, "remember_me": remember,
        }, client=client)
        self.assertEqual(result.status_code, 200)
        return result

    def stage_model(self):
        with app.app_context():
            namespace = db.session.get(ArtifactNamespace, 1).token
        directory = self.root / namespace / str(self.owner_id)
        directory.mkdir(parents=True)
        (directory / MODEL).write_bytes(OBJ)
        return directory

    def test_artifacts_are_isolated_when_a_new_database_reuses_the_user_id(self):
        directory = self.stage_model()
        self.login()
        converted = self.post(f"/api/convert/{MODEL}", {"format": "obj"})
        self.assertEqual(converted.status_code, 200)
        converted_url = converted.json["url"]
        for path in (f"/models/{MODEL}", converted_url):
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)

        legacy_directory = self.root / str(self.owner_id)
        legacy_directory.mkdir()
        (legacy_directory / MODEL).write_bytes(OBJ)
        with app.app_context():
            db.engine.dispose()
            init_local_db()
            replacement = User(
                username="demo-replacement",
                email="demo-replacement@example.invalid",
                password=generate_password_hash(PASSWORD, method="pbkdf2:sha256:1000"),
            )
            db.session.add(replacement)
            db.session.commit()
            self.assertEqual(replacement.id, self.owner_id)

        self.client = app.test_client()
        self.login("demo-replacement")
        for path in (f"/models/{MODEL}", f"/download_model/{MODEL}", f"/view_model?filename={MODEL}", converted_url):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.get("/user_models").json["models"], [])
        self.assertEqual((directory / MODEL).read_bytes(), OBJ)

    def test_file_database_namespace_survives_reopen_but_changes_on_replacement(self):
        database = self.root.parent / "disposable.sqlite"

        def reopen_database():
            isolated = Flask(__name__)
            isolated.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{database.as_posix()}"
            db.init_app(isolated)
            with isolated.app_context():
                init_local_db()
                namespace = db.session.get(ArtifactNamespace, 1).token
                db.session.remove()
                db.engine.dispose()
            return namespace

        namespace = reopen_database()
        self.assertEqual(reopen_database(), namespace)
        database.rename(database.with_suffix(".previous"))
        self.assertNotEqual(reopen_database(), namespace)

    def test_file_database_configuration_preserves_the_archive(self):
        instance = self.root.parent / "instance"
        instance.mkdir()
        archive = instance / "users.db"
        with closing(sqlite3.connect(archive)) as connection, connection:
            connection.execute("CREATE TABLE archive_marker (id INTEGER PRIMARY KEY)")
        original = archive.read_bytes()
        selected = archive.with_name("users.db?check_same_thread=false")

        spec = importlib.util.spec_from_file_location("structo_archive_test", Path(app.root_path) / "app.py")
        isolated = importlib.util.module_from_spec(spec)
        for value in ("", f"sqlite:///{selected.as_posix()}", f"sqlite:///{archive.as_posix()}"):
            with (
                self.subTest(value=value),
                patch.object(Flask, "auto_find_instance_path", return_value=str(instance)),
                patch.dict(os.environ, {"STRUCTO_LOCAL_DB": str(selected), "STRUCTO_DATABASE_URL": value}),
                self.assertRaisesRegex(RuntimeError, "STRUCTO_DATABASE_URL"),
            ):
                spec.loader.exec_module(isolated)
        self.assertFalse(selected.exists())
        self.assertEqual(archive.read_bytes(), original)

    def test_local_pages_assets_and_disabled_proxy(self):
        for path in ("/", "/generate", "/about", "/prompt_guide", "/pay", "/static/js/structo.js",
                     "/static/vendor/three.min.js", "/static/vendor/OBJLoader.js", "/static/vendor/OrbitControls.js"):
            with self.subTest(path=path), self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        with self.client.get("/") as landing:
            for name in ("model-preview.svg", "demo-preview.svg"):
                path = f"/static/pictures/{name}"
                with self.subTest(path=path), self.client.get(path) as response:
                    self.assertIn(f'src="{path}"'.encode(), landing.data)
                    self.assertIn("img-src 'self' data: blob:", landing.headers["Content-Security-Policy"])
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.mimetype, "image/svg+xml")
        self.assertEqual(self.client.get("/account").status_code, 302)
        self.assertEqual(self.client.get("/check_generator_status").status_code, 200)
        self.assertEqual(self.client.get("/generation_progress").status_code, 401)
        self.assertEqual(self.post("/generate_model", {"prompt": "synthetic cube"}).status_code, 401)
        for path in ("/proxy/health", "/proxy/status", "/proxy/diagnose", "/proxy/progress",
                     "/proxy/download/demo.obj", "/proxy/serve_model/demo.obj", "/output/demo.obj",
                     "/static/models/converted/demo.stl",
                     "/static/../instance/users.db", "/instance/users.db", "/structo.sql"):
            self.assertEqual(self.client.get(path).status_code, 404)
        static_root = self.root.parent / "static"
        legacy_model = static_root / "models" / MODEL
        legacy_model.parent.mkdir(parents=True)
        legacy_model.write_bytes(OBJ)
        with patch("app.STATIC_ROOT", static_root):
            self.assertEqual(self.client.get(f"/static/models/{MODEL}").status_code, 404)
            self.login()
            self.assertEqual(self.client.get(f"/static/models/{MODEL}").status_code, 404)
        self.assertEqual(self.client.post("/proxy/generate", json={}).status_code, 404)

    def test_rejects_external_host_and_peer(self):
        self.assertEqual(self.client.get("/", base_url="http://invalid.example").status_code, 400)
        self.assertEqual(self.client.get("/", environ_overrides={"REMOTE_ADDR": "192.0.2.3"},
                                         headers={"X-Forwarded-For": "127.0.0.1"}).status_code, 403)

    def test_inline_scripts_have_per_response_nonces(self):
        policies = []
        for _ in range(2):
            with self.client.get("/") as response:
                policy = response.headers["Content-Security-Policy"]
                script_policy = next(rule for rule in policy.split("; ") if rule.startswith("script-src "))
                self.assertNotIn("'unsafe-inline'", script_policy)
                nonce = script_policy.split("'nonce-", 1)[1].rstrip("'")
                self.assertRegex(nonce, r"^[0-9a-f]{48}$")
                self.assertIn(f'<script nonce="{nonce}">', response.get_data(as_text=True))
                self.assertIn("script-src-attr 'none'", policy)
                policies.append(script_policy)
        self.assertNotEqual(*policies)

    def test_csrf_required_for_all_mutations_and_rotates(self):
        self.client.get("/")
        before = self.client.get_cookie("structo_csrf").value
        routes = ("/auth", "/logout", "/reset_password", "/verify_code", "/set_language",
                  "/update_profile", "/change_password", "/generate_model", "/translate", "/api/convert/demo.obj")
        for path in routes:
            with self.subTest(path=path):
                self.assertEqual(self.client.post(path, json={}).status_code, 403)
                self.assertEqual(self.post(path, {}, token="invalid").status_code, 403)
        self.login()
        self.assertNotEqual(self.client.get_cookie("structo_csrf").value, before)
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.assertTrue(self.client.get("/auth_status").json["authenticated"])
        self.assertEqual(self.post("/logout", {}, token=before).status_code, 403)
        signed_cookie = self.client.get_cookie("structo_session").value
        self.assertEqual(self.post("/logout", {}).status_code, 200)
        self.assertFalse(self.client.get("/auth_status").json["authenticated"])
        # An in-flight response can return an earlier cookie after logout.
        self.client.set_cookie("structo_session", signed_cookie)
        self.assertFalse(self.client.get("/auth_status").json["authenticated"])

    def test_head_does_not_change_language_preference(self):
        self.assertEqual(self.post("/set_language", {"lang": "en"}).status_code, 200)
        for data in (None, {"lang": "ru"}):
            with self.subTest(data=data):
                result = self.client.head("/set_language", json=data)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.data, b"")
                self.assertEqual(self.client.get("/set_language").json, {"lang": "en"})

    def test_cookie_flags_and_explicit_https_mode(self):
        response = self.login(remember=True)
        session_cookie = next(item for item in response.headers.getlist("Set-Cookie") if item.startswith("structo_session="))
        self.assertIn("HttpOnly", session_cookie)
        self.assertIn("SameSite=Lax", session_cookie)
        self.assertIn("Expires=", session_cookie)
        self.assertNotIn("; Secure", session_cookie)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        with patch.dict(app.config, {"SESSION_COOKIE_SECURE": True}):
            secure_client = app.test_client()
            cookies = secure_client.get("/", base_url="https://localhost").headers.getlist("Set-Cookie")
            self.assertEqual(len(cookies), 2)
            self.assertTrue(all("; Secure" in item for item in cookies))

    def test_email_actions_do_not_enumerate_or_change_accounts(self):
        known = self.post("/reset_password", {"username": "demo-owner"})
        unknown = self.post("/reset_password", {"username": "demo-missing"})
        self.assertEqual(known.status_code, 503)
        self.assertEqual(known.json, unknown.json)
        self.assertEqual(self.post("/auth", {"action": "register"}).status_code, 503)
        self.assertEqual(self.post("/auth", {"action": "resend_code"}).status_code, 503)
        self.assertEqual(self.post("/verify_code", {"code": 0}).status_code, 503)
        self.login()

    def test_auth_limit_ignores_forwarded_headers_and_expires(self):
        payload = {"action": "login", "username": "demo-missing", "password": PASSWORD}
        with patch("app.monotonic", return_value=100) as clock:
            for index in range(AUTH_LIMIT):
                self.assertEqual(self.post("/auth", payload, headers={"X-Forwarded-For": f"192.0.2.{index}"}).status_code, 401)
            limited = self.post("/auth", payload, client=app.test_client())
            self.assertEqual(limited.status_code, 429)
            self.assertGreater(int(limited.headers["Retry-After"]), 0)
            clock.return_value += AUTH_WINDOW_SECONDS
            self.assertEqual(self.post("/auth", payload).status_code, 401)
        for _ in range(AUTH_LIMIT):
            self.assertEqual(self.post("/reset_password", {"username": "demo-owner"}).status_code, 503)
        self.assertEqual(self.post("/reset_password", {}).status_code, 429)

    def test_auth_errors_and_logs_exclude_input_and_exception_details(self):
        marker = "synthetic-private-marker"
        with self.assertLogs(app.logger, level="INFO") as logs:
            response = self.post("/auth", {"action": "login", "username": marker, "password": marker})
            self.assertEqual(response.status_code, 401)
            with patch("app.check_password_hash", side_effect=RuntimeError(marker)):
                response = self.post("/auth", {"action": "login", "username": marker, "password": marker})
                self.assertEqual(response.status_code, 500)
                self.assertNotIn(marker, response.get_data(as_text=True))
        self.assertNotIn(marker, "\n".join(logs.output))

    def test_request_parser_logs_status_without_request_text(self):
        handler = object.__new__(LocalRequestHandler)
        handler.client_address = ("127.0.0.1", 0)
        handler.command = "HEAD"
        marker = "synthetic-private-marker"
        handler.requestline = marker
        with (
            patch.object(handler, "send_response") as send_response,
            patch.object(handler, "send_header"),
            patch.object(handler, "end_headers"),
            self.assertLogs("werkzeug", level="INFO") as logs,
        ):
            handler.send_error(400, message=marker)
            handler.log_request(400)
        send_response.assert_called_once_with(400, "Bad Request")
        self.assertIn("code 400, message Bad Request", logs.output[0])
        self.assertIn("HTTP response 400", logs.output[1])
        self.assertNotIn(marker, "\n".join(logs.output))

    def test_invalid_request_target_is_rejected_before_wsgi_without_a_traceback(self):
        marker = b"synthetic-private-marker"
        stderr = StringIO()
        with make_server("127.0.0.1", 0, app, request_handler=LocalRequestHandler) as server:
            with create_connection(server.server_address, timeout=5) as client:
                client.sendall(b"GET http://[" + marker + b"/ HTTP/1.1\r\nHost: localhost\r\n\r\n")
                with redirect_stderr(stderr), self.assertLogs("werkzeug", level="INFO") as logs:
                    server.handle_request()
                with client.makefile("rb") as response:
                    raw_response = response.read()

        self.assertEqual(stderr.getvalue(), "")
        status_line = raw_response.partition(b"\r\n")[0]
        self.assertEqual(status_line.split()[1:], [b"400", b"Bad", b"Request"])
        self.assertNotIn(marker, raw_response)
        self.assertIn("code 400, message Bad Request", logs.output[0])
        self.assertNotIn(marker.decode("ascii"), "\n".join(logs.output))

    def test_password_change_invalidates_other_sessions(self):
        other = app.test_client()
        self.login()
        self.login(client=other)
        with self.client.session_transaction() as before:
            auth_id = before["auth_id"]
            csrf_token = before["csrf_token"]
        response = self.post("/change_password", {"current_password": PASSWORD, "new_password": "updated-demo-password"})
        self.assertEqual(response.status_code, 200)
        with self.client.session_transaction() as after:
            self.assertEqual(after["auth_id"], auth_id)
            self.assertNotEqual(after["csrf_token"], csrf_token)
        self.assertTrue(self.client.get("/auth_status").json["authenticated"])
        self.assertFalse(other.get("/auth_status").json["authenticated"])
        with app.app_context():
            user = db.session.get(User, self.owner_id)
            self.assertTrue(check_password_hash(user.password, "updated-demo-password"))
            self.assertFalse(check_password_hash(user.password, PASSWORD))

    def test_file_database_logout_revokes_concurrent_password_change_session(self):
        database = self.root.parent / "concurrent.sqlite"
        spec = importlib.util.spec_from_file_location("structo_file_test", Path(app.root_path) / "app.py")
        isolated = importlib.util.module_from_spec(spec)
        with (
            patch("structo_db.postgres_url", return_value=URL.create("sqlite", database=str(database))),
            patch.dict(os.environ, {"STRUCTO_SECRET_KEY": "", "STRUCTO_SECURE_COOKIES": ""}),
        ):
            spec.loader.exec_module(isolated)
        with isolated.app.app_context():
            self.assertEqual(Path(isolated.db.engine.url.database), database)
            self.addCleanup(isolated.db.engine.dispose)
            init_local_db()
            isolated.db.session.add(isolated.User(
                username="demo-owner",
                email="demo-owner@example.invalid",
                password=generate_password_hash(PASSWORD, method="pbkdf2:sha256:1000"),
            ))
            isolated.db.session.commit()

        change_client = isolated.app.test_client()
        logout_client = isolated.app.test_client()
        self.login(client=change_client)
        # Two tabs share the same login, but receive their response cookies independently.
        for name in ("structo_session", "structo_csrf"):
            logout_client.set_cookie(name, change_client.get_cookie(name).value)
        start = Barrier(2, timeout=5)

        def post_concurrently(path, data, client):
            start.wait()
            return self.post(path, data, client=client)

        new_password = "updated-demo-password"
        with ThreadPoolExecutor(max_workers=2) as requests:
            change = requests.submit(post_concurrently, "/change_password", {
                "current_password": PASSWORD, "new_password": new_password,
            }, change_client)
            logout = requests.submit(post_concurrently, "/logout", {}, logout_client)
            self.assertEqual(logout.result(timeout=10).status_code, 200)
            change_status = change.result(timeout=10).status_code
            self.assertIn(change_status, (200, 401))

        for client in (change_client, logout_client):
            self.assertFalse(client.get("/auth_status").json["authenticated"])
        with isolated.app.app_context():
            user = isolated.db.session.get(isolated.User, 1)
            expected_password = new_password if change_status == 200 else PASSWORD
            self.assertTrue(check_password_hash(user.password, expected_password))

    def test_auth_status_cannot_roll_back_concurrent_password_change(self):
        other = app.test_client()
        self.login()
        self.login(client=other)
        new_password = "updated-demo-password"
        update_pending = Event()
        read_arrived = Event()
        read_finished = Event()
        session_class = db.session.session_factory.class_
        commit = session_class.commit
        wsgi_app = app.wsgi_app

        def wait_before_commit(database_session):
            update_pending.set()
            if not read_arrived.wait(5):
                raise TimeoutError("The auth status request did not reach Flask")
            # Give an unprotected read time to finish and roll back the shared connection.
            read_finished.wait(1)
            commit(database_session)

        def observe_request(environ, start_response):
            if environ["PATH_INFO"] == "/auth_status":
                read_arrived.set()
            return wsgi_app(environ, start_response)

        def read_status():
            try:
                return other.get("/auth_status")
            finally:
                read_finished.set()

        with (
            patch.object(session_class, "commit", wait_before_commit),
            patch.object(app, "wsgi_app", observe_request),
            ThreadPoolExecutor(max_workers=2) as requests,
        ):
            change = requests.submit(self.post, "/change_password", {
                "current_password": PASSWORD, "new_password": new_password,
            })
            self.assertTrue(update_pending.wait(5))
            read = requests.submit(read_status)
            self.assertEqual(change.result(timeout=10).status_code, 200)
            self.assertFalse(read.result(timeout=10).json["authenticated"])

        credentials = {"action": "login", "username": "demo-owner"}
        self.assertEqual(self.post("/auth", {**credentials, "password": PASSWORD},
                                   client=app.test_client()).status_code, 401)
        self.assertEqual(self.post("/auth", {**credentials, "password": new_password},
                                   client=app.test_client()).status_code, 200)
        self.assertTrue(self.client.get("/auth_status").json["authenticated"])

    def test_html_sign_in_returns_to_local_page_after_session_expiry(self):
        self.stage_model()
        target = f"/view_model?filename={MODEL}"
        next_response = self.client.get(target)
        self.assertEqual(next_response.status_code, 302)
        self.assertEqual(self.client.get(next_response.location).status_code, 200)
        credentials = {"action": "login", "username": "demo-owner", "password": PASSWORD}
        signed_in = self.post("/auth", {**credentials, "next": target})
        self.assertEqual(signed_in.json, {"success": True, "next": target})
        self.assertEqual(self.client.get(target).status_code, 200)

        with self.client.session_transaction() as browser_session:
            active_sessions[browser_session["auth_id"]] = 0
        expired = self.client.get("/account")
        self.assertEqual(expired.location, "/login?next=/account")
        self.assertEqual(self.client.get("/user_models").status_code, 401)
        self.assertEqual(self.client.get(f"/models/{MODEL}").status_code, 401)
        self.assertEqual(self.client.get(expired.location).status_code, 200)
        for unsafe in ("https://example.invalid/account", "//example.invalid", r"/\example.invalid", "/%2fexample.invalid"):
            with self.subTest(unsafe=unsafe):
                result = self.post("/auth", {**credentials, "next": unsafe})
                self.assertEqual(result.json["next"], "/generate")

    def test_private_artifact_and_conversion_round_trip(self):
        self.stage_model()
        for path in (f"/models/{MODEL}", f"/download_model/{MODEL}", "/download_converted/demo_stl.stl"):
            self.assertEqual(self.client.get(path).status_code, 401)
            self.assertEqual(self.client.head(path).status_code, 401)
        self.assertEqual(self.post(f"/api/convert/{MODEL}", {"format": "stl"}).status_code, 401)
        self.login()
        for path in (f"/models/{MODEL}", f"/download_model/{MODEL}"):
            with self.client.get(path) as response:
                self.assertEqual(response.data, OBJ)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
        with app.app_context():
            self.assertEqual(DownloadedFile.query.count(), 0)
        self.assertEqual(self.client.get("/user_models").json["models"][0]["filename"], MODEL)
        self.assertEqual(self.post(f"/api/convert/{MODEL}", {"format": []}).status_code, 400)
        converted = self.post(f"/api/convert/{MODEL}", {"format": "stl", "prompt": "synthetic mesh"})
        self.assertEqual(converted.status_code, 200)
        self.assertNotIn("path", converted.json)
        path = converted.json["url"]
        with self.client.get(path) as response:
            self.assertEqual(response.status_code, 200)
            self.assertGreater(len(response.data), 0)
            self.assertIn("attachment", response.headers["Content-Disposition"])
        other = app.test_client()
        self.login("demo-other", client=other)
        for url in (f"/models/{MODEL}", f"/download_model/{MODEL}", path, f"/view_model?filename={MODEL}"):
            self.assertEqual(other.get(url).status_code, 404)
        self.assertEqual(self.post(f"/api/convert/{MODEL}", {"format": "stl"}, client=other).status_code, 404)
        self.assertEqual(other.get("/user_models").json["models"], [])

    def test_escaped_view_and_rejected_paths(self):
        self.stage_model()
        self.login()
        self.assertEqual(self.post("/set_language", {"lang": "en"}).status_code, 200)
        self.assertEqual(self.post("/set_language", {"lang": []}).status_code, 400)
        response = self.client.get("/view_model", query_string={"filename": MODEL, "prompt": "<strong>demo</strong>"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"&lt;strong&gt;demo&lt;/strong&gt;", response.data)
        self.assertNotIn(b"<strong>demo</strong>", response.data)
        self.assertNotIn(b'class="model-created"', response.data)
        for name in ("..%2fdemo.obj", "..%5cdemo.obj", "%00demo.obj", "demo.obj%3astream", "NUL.obj",
                     "demo.html", "demo.obj.", "converted%2fdemo.obj"):
            with self.subTest(name=name):
                self.assertEqual(self.client.get(f"/models/{name}").status_code, 404)
                self.assertEqual(self.client.get(f"/download_converted/{name}").status_code, 404)
                self.assertEqual(self.post(f"/api/convert/{name}", {"format": "obj"}).status_code, 404)

    def test_redirected_artifact_directory_is_rejected(self):
        directory = self.stage_model()
        destination = self.root.parent / "outside"
        destination.mkdir()
        (destination / "demo_obj.obj").write_bytes(OBJ)
        alias = directory / "converted"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(destination), str(alias))
            self.addCleanup(alias.rmdir)
        else:
            alias.symlink_to(destination, target_is_directory=True)
            self.addCleanup(alias.unlink)
        self.login()
        self.assertEqual(self.client.get("/download_converted/demo_obj.obj").status_code, 404)
        self.assertEqual(self.post(f"/api/convert/{MODEL}", {"format": "obj"}).status_code, 404)
        self.assertEqual(list(destination.iterdir()), [destination / "demo_obj.obj"])
        self.assertEqual((destination / "demo_obj.obj").read_bytes(), OBJ)

    def test_hard_linked_artifact_is_rejected(self):
        directory = self.stage_model()
        alias = directory / "linked.obj"
        os.link(directory / MODEL, alias)
        self.login()
        self.assertEqual(self.client.get("/models/linked.obj").status_code, 404)
        self.assertEqual(self.client.get("/download_model/linked.obj").status_code, 404)
        self.assertEqual(self.post("/api/convert/linked.obj", {"format": "obj"}).status_code, 404)
        self.assertEqual(self.client.get("/user_models").json["models"], [])


if __name__ == "__main__":
    unittest.main()
