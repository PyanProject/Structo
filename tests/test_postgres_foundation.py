import importlib.util
import os
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from werkzeug.security import generate_password_hash

from structo_db import ArtifactNamespace, AuditEvent, DownloadedFile, Role, Subscription, Tariff, User, db, postgres_url


ROOT = Path(__file__).resolve().parents[1]


class PostgreSQLConfigurationTests(unittest.TestCase):
    def test_requires_an_explicit_loopback_psycopg_database(self):
        for value in ("", "sqlite://", "postgresql://demo@localhost/structo",
                      "postgresql+psycopg://demo@192.0.2.1/structo",
                      "postgresql+psycopg://demo@localhost",
                      "postgresql+psycopg://demo@localhost/structo?hostaddr=192.0.2.1"):
            with self.subTest(value=value), patch.dict(os.environ, {"STRUCTO_DATABASE_URL": value}):
                with self.assertRaisesRegex(RuntimeError, "STRUCTO_DATABASE_URL"):
                    postgres_url()


@unittest.skipUnless(os.environ.get("STRUCTO_TEST_DATABASE_URL"), "Set STRUCTO_TEST_DATABASE_URL for PostgreSQL 17 tests")
class PostgreSQLFoundationTests(unittest.TestCase):
    def test_migration_persistence_bootstrap_and_login(self):
        url = postgres_url("STRUCTO_TEST_DATABASE_URL")
        main_url = os.environ.get("STRUCTO_DATABASE_URL")
        if not url.database.endswith("_test") or (main_url and url.database == make_url(main_url).database):
            self.fail("Use a separate disposable PostgreSQL database with a name ending in _test.")

        schema = "structo_test_" + token_hex(8)
        engine = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5})
        self.addCleanup(engine.dispose)
        try:
            with engine.begin() as connection:
                version = int(connection.scalar(text("SHOW server_version_num")))
                self.assertEqual(version // 10000, 17)
                self.assertFalse(inspect(connection).get_table_names(schema="public"),
                                 "Use an empty disposable database for this test.")
                connection.execute(text(f"CREATE SCHEMA {schema}"))
        except OperationalError:
            self.fail("Could not connect to the disposable PostgreSQL 17 database.")

        def drop_test_schema():
            with engine.begin() as connection:
                connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))

        self.addCleanup(drop_test_schema)
        config = Config(str(ROOT / "alembic.ini"))
        head = ScriptDirectory.from_config(config).get_current_head()
        self.assertIsNotNone(head)
        with patch.dict(os.environ, {
            "STRUCTO_DATABASE_URL": os.environ["STRUCTO_TEST_DATABASE_URL"],
            "PGOPTIONS": f"-c search_path={schema}",
        }):
            command.upgrade(config, "head")
            command.upgrade(config, "head")
            command.check(config)
            spec = importlib.util.spec_from_file_location("structo_postgres_test", ROOT / "app.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.verify_app(module)
            with module.app.app_context():
                previous_namespace = db.session.get(ArtifactNamespace, 1).token
            command.downgrade(config, "base")
            with engine.connect() as connection:
                self.assertEqual(inspect(connection).get_table_names(schema=schema), ["alembic_version"])
            command.upgrade(config, "head")
            command.check(config)
            with module.app.app_context(), db.engine.connect() as connection:
                self.assertEqual(MigrationContext.configure(connection).get_current_revision(), head)
                self.assertEqual(User.query.count(), 0)
                self.assertNotEqual(db.session.get(ArtifactNamespace, 1).token, previous_namespace)
                self.addCleanup(db.engine.dispose)

    def verify_app(self, module):
        application = module.app
        application.config["TESTING"] = True
        application.add_url_rule("/_test_admin", view_func=lambda: (str(module.require_admin().id), 200))
        with application.app_context():
            engine = db.engine
        try:
            with TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                application.config["ARTIFACT_ROOT"] = root
                self.verify_database_and_access(application, engine)
        finally:
            engine.dispose()

    def verify_database_and_access(self, application, engine):
        password = token_hex(20)
        with application.app_context():
            self.assertEqual({role.name for role in Role.query}, {"member", "admin"})
            self.assertEqual({tariff.id: tariff.code for tariff in Tariff.query},
                             {1: "free", 2: "pro", 3: "business"})
            namespace = db.session.get(ArtifactNamespace, 1).token
            member = User(username="demo-member", email="demo-member@example.invalid",
                          password=generate_password_hash(password, method="pbkdf2:sha256"))
            db.session.add(member)
            db.session.flush()
            member_id = member.id
            db.session.add(Subscription(user_id=member_id, tariff_id=2))
            db.session.commit()

        runner = application.test_cli_runner()
        for username, email, expected in (
            ("demo-admin", "demo-admin@example.invalid", 0),
            ("demo-admin", "demo-admin@example.invalid", 1),
            ("demo-member", "demo-member@example.invalid", 1),
        ):
            result = runner.invoke(args=["bootstrap-admin", "--username", username, "--email", email],
                                   input=f"{password}\n{password}\n")
            self.assertEqual(result.exit_code, expected, "Unexpected bootstrap exit status.")
            self.assertTrue(password not in result.output, "Bootstrap exposed password input.")
        engine.dispose()

        with application.app_context():
            self.assertEqual(db.session.get(ArtifactNamespace, 1).token, namespace)
            self.assertEqual(db.session.get(User, member_id).role, "member")
            self.assertEqual(db.session.get(User, member_id).subscription, 2)
            admin = User.query.filter_by(role="admin").one()
            entry = AuditEvent.query.one()
            self.assertEqual((entry.action, entry.user_id), ("admin_bootstrapped", admin.id))
            self.assertIsNotNone(entry.created_at.tzinfo)

        self.assertEqual(application.test_client().get("/_test_admin").status_code, 401)
        for username, status, plan in (("demo-member", 403, 2), ("demo-admin", 200, 1)):
            client = application.test_client()
            self.assertEqual(client.get("/generate").status_code, 200)
            response = client.post("/auth", headers={"X-CSRF-Token": client.get_cookie("structo_csrf").value},
                                   json={"action": "login", "username": username, "password": password})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(client.get("/auth_status").json["authenticated"])
            self.assertEqual(client.get("/api/subscription").json["subscription"], plan)
            self.assertEqual(client.get("/_test_admin").status_code, status)
            if status == 403:
                self.verify_artifacts(application, client, namespace, member_id)

    def verify_artifacts(self, application, client, namespace, member_id):
        directory = application.config["ARTIFACT_ROOT"] / namespace / str(member_id)
        directory.mkdir(parents=True)
        (directory / "demo.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="ascii")
        with client.get("/models/demo.obj") as source:
            self.assertEqual(source.status_code, 200)
        headers = {"X-CSRF-Token": client.get_cookie("structo_csrf").value}
        rejected = client.post("/api/convert/demo.obj", headers=headers, json={"format": "stl", "prompt": "\x00"})
        self.assertEqual(rejected.status_code, 400)
        converted = client.post("/api/convert/demo.obj", headers=headers, json={"format": "stl", "prompt": "demo"})
        self.assertEqual(converted.status_code, 200)
        with application.app_context():
            record = DownloadedFile.query.one()
            self.assertEqual(record.user_id, member_id)
            self.assertIsNotNone(record.download_time.tzinfo)
