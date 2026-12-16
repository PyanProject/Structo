import importlib.util
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
from time import monotonic, sleep
from unittest.mock import patch
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from werkzeug.security import generate_password_hash
from werkzeug.serving import make_server

from generation_queue import MAX_ATTEMPTS, database_time
from structo_db import (
    AuditEvent, CustomerNote, GenerationError, GenerationJob, SupportMessage, SupportTicket, User, WorkerHeartbeat,
    db, postgres_url,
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
        self.request_handler = module.LocalRequestHandler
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

    def test_notification_counts_and_persistent_per_admin_read_position(self):
        counts = "/admin/notifications"
        self.assertEqual(self.app.test_client().get(counts).status_code, 302)
        self.assertEqual(self.member.get(counts).status_code, 403)
        self.assertEqual(self.admin.get(counts).json, {"tickets": 0, "jobs": 0})

        with self.app.app_context():
            db.session.add(User(username="second-admin", email="second@example.invalid", role="admin",
                                password=generate_password_hash(self.password, method="pbkdf2:sha256:1000")))
            db.session.commit()
        second_admin = self.sign_in("second-admin")
        self.assertEqual(self.post_form(f"{self.user_path}/tickets", subject="Admin opening",
                                       body="Admin body").status_code, 303)
        self.assertEqual(self.admin.get(counts).json["tickets"], 0)
        created = self.post_form("/account/support", client=self.member, subject="Client opening", body="First")
        ticket_id = int(created.headers["Location"].rsplit("/", 1)[1])
        path = f"/admin/tickets/{ticket_id}"
        read = path + "/read"
        self.assertEqual(self.admin.get(path).status_code, 200)
        self.assertEqual(self.admin.get(counts).json["tickets"], 1)
        self.assertEqual(self.admin.post(read, data={"message_id": 0}).status_code, 403)
        self.assertEqual(self.post_form(read, client=self.member, message_id=0).status_code, 403)
        self.assertEqual(self.post_form(read, message_id=0).status_code, 204)
        self.assertEqual(self.sign_in("demo-admin").get(counts).json["tickets"], 0)
        self.assertEqual(second_admin.get(counts).json["tickets"], 1)
        self.assertEqual(self.post_form(path + "/messages", body="Admin reply").status_code, 303)
        self.assertEqual(self.admin.get(counts).json["tickets"], 0)
        for body in ("Second", "Third"):
            self.assertEqual(self.post_form(created.headers["Location"] + "/messages", client=self.member,
                                            body=body).status_code, 303)
        with self.app.app_context():
            admin_reply, earlier, latest = db.session.scalars(
                db.select(SupportMessage.id).where(SupportMessage.ticket_id == ticket_id).order_by(SupportMessage.id),
            ).all()
        self.assertEqual(self.admin.get(counts).json["tickets"], 1)
        self.assertEqual(self.post_form(read, message_id=admin_reply).status_code, 404)
        self.assertEqual(self.post_form(read, message_id=earlier).status_code, 204)
        self.assertEqual(self.admin.get(counts).json["tickets"], 1)
        self.assertEqual(self.post_form(read, message_id=latest).status_code, 204)
        self.assertEqual(self.post_form(read, message_id=earlier).status_code, 204)
        self.assertEqual(self.admin.get(counts).json["tickets"], 0)
        self.assertEqual(second_admin.get(counts).json["tickets"], 1)

        job = UUID(self.submit_job())
        self.assertEqual(self.admin.get(counts).json["jobs"], 1)
        self.assertEqual(self.worker_post("claim").status_code, 200)
        self.assertEqual(self.admin.get(counts).json["jobs"], 1)
        with self.app.app_context():
            row = db.session.get(GenerationJob, job)
            row.state, row.finished_at = "succeeded", database_time()
            row.lease_expires_at = None
            db.session.commit()
        self.assertEqual(self.admin.get(counts).json["jobs"], 0)

    def browser_origin(self):
        server = make_server("127.0.0.1", 0, self.app, threaded=True,
                             request_handler=self.request_handler)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_browser_notification_badges_update_in_two_tabs(self):
        from playwright.sync_api import expect, sync_playwright

        origin = self.browser_origin()
        cookie = self.admin.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            context = browser.new_context()
            context.add_cookies([{"name": cookie.key, "value": cookie.value, "url": origin}])
            first, second = context.new_page(), context.new_page()
            try:
                first.goto(origin + "/admin/audit")
                second.goto(origin + "/admin/dashboard")
                for page in (first, second):
                    expect(page.locator('[data-notification-count]')).to_have_count(2)
                    for kind in ("tickets", "jobs"):
                        expect(page.locator(f'[data-notification-count="{kind}"]')).to_be_hidden()

                created = self.post_form("/account/support", client=self.member, subject="Poll", body="Client")
                self.assertEqual(created.status_code, 303)
                job_id = self.submit_job()
                for page in (first, second):
                    page.bring_to_front()
                    for kind in ("tickets", "jobs"):
                        badge = page.locator(f'[data-notification-count="{kind}"]')
                        expect(badge).to_be_visible(timeout=12_000)
                        expect(badge).to_have_text("1")

                ticket_id = created.headers["Location"].rsplit("/", 1)[1]
                second.goto(f"{origin}/admin/tickets/{ticket_id}")
                expect(second.locator('[data-notification-count="jobs"]')).to_have_text("1")
                first.bring_to_front()
                expect(first.locator('[data-notification-count="tickets"]')).to_be_hidden(timeout=12_000)
                expect(first).to_have_url(origin + "/admin/audit")
                second.bring_to_front()
                self.assertEqual(self.post_form(created.headers["Location"] + "/messages", client=self.member,
                                                body="New while ticket is open").status_code, 303)
                expect(second.locator('[data-notification-count="tickets"]')).to_have_text("1", timeout=12_000)
                second.reload()
                expect(second.locator('[data-notification-count="jobs"]')).to_have_text("1")
                expect(second.locator('[data-notification-count="tickets"]')).to_be_hidden()

                claim = self.worker_post("claim").json
                self.assertEqual(claim["job_id"], job_id)
                self.assertEqual(self.worker_post(f"jobs/{job_id}/complete", claim["lease_token"],
                                                  data=OBJ, content_type="model/obj").status_code, 204)
                for page in (first, second):
                    page.bring_to_front()
                    expect(page.locator('[data-notification-count="jobs"]')).to_be_hidden(timeout=12_000)
            finally:
                browser.close()

    def test_browser_unread_ticket_rows_follow_counts_filters_and_admin(self):
        from playwright.sync_api import expect, sync_playwright

        with self.app.app_context():
            db.session.add(User(username="second-admin", email="second@example.invalid", role="admin",
                                password=generate_password_hash(self.password, method="pbkdf2:sha256:1000")))
            db.session.commit()
        second_admin = self.sign_in("second-admin")
        first = self.post_form("/account/support", client=self.member, subject="Open", body="First")
        other = self.post_form("/account/support", client=self.member, subject="In progress", body="Other")
        first_id = first.location.rsplit("/", 1)[1]
        other_id = other.location.rsplit("/", 1)[1]
        self.assertEqual(self.post_form(f"/admin/tickets/{other_id}/status", status="in_progress").status_code, 303)
        origin = self.browser_origin()
        filtered_url = origin + "/admin/tickets?status=open"
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            try:
                def authenticated_context(client):
                    context = browser.new_context()
                    cookie = client.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
                    context.add_cookies([{"name": cookie.key, "value": cookie.value, "url": origin}])
                    return context

                context = authenticated_context(self.admin)
                filtered, all_tickets = context.new_page(), context.new_page()
                independent = authenticated_context(second_admin).new_page()
                filtered.goto(filtered_url)
                all_tickets.goto(origin + "/admin/tickets")
                independent.goto(filtered_url)

                def check(page, count, highlighted):
                    page.bring_to_front()
                    expect(page.locator('[data-notification-count="tickets"]')).to_have_text(str(count), timeout=12_000)
                    row = page.locator(f'tr[data-ticket-id="{first_id}"]')
                    dot = row.get_by_role("img", name="Непрочитанное обращение", include_hidden=True)
                    if highlighted:
                        expect(row).to_have_class("ticket-unread")
                        expect(dot).to_be_visible()
                        expect(row.locator(".ticket-subject")).to_have_css("font-weight", "700")
                    else:
                        expect(row).not_to_have_class("ticket-unread")
                        expect(dot).to_be_hidden()

                for page in (filtered, all_tickets, independent):
                    check(page, 2, True)
                expect(filtered.locator(f'tr[data-ticket-id="{other_id}"]')).to_have_count(0)
                expect(all_tickets.locator(f'tr[data-ticket-id="{other_id}"]')).to_have_class("ticket-unread")

                all_tickets.bring_to_front()
                all_tickets.locator(f'tr[data-ticket-id="{first_id}"] a').first.click()
                expect(all_tickets.locator('[data-notification-count="tickets"]')).to_have_text("1")
                all_tickets.goto(origin + "/admin/tickets")
                check(all_tickets, 1, False)
                check(filtered, 1, False)
                check(independent, 2, True)

                self.assertEqual(self.post_form(first.location + "/messages", client=self.member,
                                                body="New customer reply").status_code, 303)
                for page in (filtered, all_tickets):
                    check(page, 2, True)
                expect(filtered).to_have_url(filtered_url)
            finally:
                browser.close()

    def test_browser_notification_badges_keep_polling_when_read_request_fails(self):
        from playwright.sync_api import expect, sync_playwright

        created = self.post_form("/account/support", client=self.member, subject="Poll", body="Client")
        self.assertEqual(created.status_code, 303)
        ticket_id = created.headers["Location"].rsplit("/", 1)[1]
        origin = self.browser_origin()
        ticket_url = f"{origin}/admin/tickets/{ticket_id}"
        read_url = ticket_url + "/read"
        cookie = self.admin.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            try:
                context = browser.new_context()
                context.add_cookies([{"name": cookie.key, "value": cookie.value, "url": origin}])
                page = context.new_page()
                page.route(read_url, lambda route: route.abort())
                page.goto(ticket_url)
                tickets = page.locator('[data-notification-count="tickets"]')
                jobs = page.locator('[data-notification-count="jobs"]')
                expect(tickets).to_be_visible(timeout=12_000)
                expect(tickets).to_have_text("1")
                expect(jobs).to_be_hidden()

                self.submit_job()
                expect(jobs).to_be_visible(timeout=12_000)
                expect(jobs).to_have_text("1")
                expect(tickets).to_have_text("1")

                with page.expect_response(lambda response: response.url == read_url and response.status == 204,
                                          timeout=12_000):
                    page.unroute(read_url)
                expect(tickets).to_be_hidden(timeout=12_000)
                expect(jobs).to_have_text("1")
                expect(page).to_have_url(ticket_url)
                self.assertEqual(self.admin.get("/admin/notifications").json, {"tickets": 0, "jobs": 1})
            finally:
                browser.close()

    def test_landing_layout_and_navigation_in_both_languages(self):
        from playwright.sync_api import expect, sync_playwright

        origin = self.browser_origin()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            try:
                context = browser.new_context(service_workers="block", reduced_motion="reduce")
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(origin + "/") else route.abort()
                ))
                page = context.new_page()
                page.goto(origin)
                expect(page.locator("#preloader")).to_be_hidden()
                for lang in ("ru", "en"):
                    if page.locator("html").get_attribute("lang") != lang:
                        page.locator(f'[data-action="language-{lang}"]').click()
                    expect(page.locator("html")).to_have_attribute("lang", lang)
                    expect(page.locator("#languageOverlay")).to_be_hidden()
                    for width in (320, 375, 390, 768, 1024, 1920):
                        with self.subTest(width=width, lang=lang):
                            page.set_viewport_size({"width": width, "height": 850})
                            page.evaluate("window.scrollTo(0, 0)")
                            bounds = page.evaluate("""() => {
                                const selectors = '.top-header button, .hero button, .section-title, .cta-button, .footer a';
                                const elements = [...document.querySelectorAll(selectors)];
                                const invalid = elements.filter(el => {
                                    const {left, right} = el.getBoundingClientRect();
                                    return left < -1 || right > document.documentElement.clientWidth + 1 ||
                                        el.scrollWidth > el.clientWidth + 1;
                                }).map(el => el.textContent.trim());
                                const buttons = [...document.querySelectorAll('.top-header button')];
                                const overlap = buttons.some((a, i) => buttons.slice(i + 1).some(b => {
                                    const p = a.getBoundingClientRect(), q = b.getBoundingClientRect();
                                    return p.left < q.right && q.left < p.right && p.top < q.bottom && q.top < p.bottom;
                                }));
                                return [document.documentElement.scrollWidth,
                                    document.documentElement.clientWidth, invalid, overlap];
                            }""")
                            self.assertEqual(bounds, [width, width, [], False])
                            page.locator("#features-nav").click()
                            page.wait_for_function("""() => {
                                const section = document.querySelector('#features').getBoundingClientRect();
                                return section.top >= document.querySelector('.top-header').getBoundingClientRect().bottom
                                    && section.top < window.innerHeight / 2;
                            }""", timeout=5_000)
                page.locator("#generate-button").click()
                expect(page).to_have_url(origin + "/generate")
            finally:
                browser.close()

    def test_landing_has_no_horizontal_overflow_in_chrome_mobile_emulation(self):
        from playwright.sync_api import expect, sync_playwright

        origin = self.browser_origin()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            try:
                context = browser.new_context(is_mobile=True, has_touch=True, device_scale_factor=3,
                                              service_workers="block")
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(origin + "/") else route.abort()
                ))
                context.add_init_script("""(() => {
                    window.maxOverflow = 0;
                    function sample() {
                        const root = document.documentElement;
                        if (document.body) {
                            window.maxOverflow = Math.max(window.maxOverflow, root.scrollWidth - root.clientWidth);
                        }
                        requestAnimationFrame(sample);
                    }
                    requestAnimationFrame(sample);
                })();""")
                for width in (320, 375, 390, 768, 769, 1024, 1920):
                    page = context.new_page()
                    try:
                        page.set_viewport_size({"width": width, "height": 650})
                        if width == 769:
                            page.add_init_script("""new MutationObserver((_, observer) => {
                                if (!document.documentElement) return;
                                document.documentElement.style.fontSize = '87.5%';
                                observer.disconnect();
                            }).observe(document, {childList: true});""")
                        page.goto(origin)
                        expect(page.locator("#preloader")).to_be_hidden()
                        if width == 769:
                            expect(page.locator("html")).to_have_css("font-size", "14px")
                        for lang in ("ru", "en"):
                            with self.subTest(width=width, lang=lang):
                                page.locator(f'[data-action="language-{lang}"]').tap()
                                expect(page.locator("html")).to_have_attribute("lang", lang)
                                expect(page.locator("#languageOverlay")).to_be_hidden()
                                page.locator("#features-nav").tap()
                                page.wait_for_function("() => scrollY > 0")
                                self.assertEqual(page.evaluate("""() => {
                                    for (const element of document.querySelectorAll('main, section, footer')) {
                                        window.scrollTo({left: 10000, top: element.offsetTop, behavior: 'instant'});
                                        if (scrollX) return scrollX;
                                    }
                                    return window.maxOverflow;
                                }"""), 0)
                    finally:
                        page.close()
            finally:
                browser.close()

    def test_dashboard_aggregates_real_rows_and_omits_unknown_timings(self):
        empty = self.admin.get("/admin/")
        self.assertEqual(empty.status_code, 200)
        for message in ("Задач генерации пока нет.".encode(), "Завершённых задач пока нет.".encode(), "Нет данных об ожидании.".encode(),
                        "Нет данных о длительности.".encode(), "Сигнал от GPU-воркера ещё не получен.".encode()):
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
        for metric in ("Пользователи</dt><dd>3".encode(), "Всего генераций</dt><dd>5".encode(), "В очереди</dt><dd>1".encode(), "Выполняется</dt><dd>0".encode(),
                       "Успешно</dt><dd>2".encode(), "Ошибка</dt><dd>2".encode(), "50,0%".encode(), "2 из 4 завершённых задач".encode(),
                       "20,0 с".encode(), "80,0 с".encode()):
            self.assertIn(metric, response.data)
        self.assertEqual(response.data.count("замеров: 3".encode()), 2)
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.filter_by(state="running").count(), 1)

    def test_elapsed_time_and_lease_across_repeated_local_hour(self):
        import generation_queue as queue
        from crm import ERROR_PERIODS

        job_id = UUID(self.submit_job())
        with self.app.app_context():
            db.session.execute(text("SET LOCAL TIME ZONE 'America/New_York'"))
            start, end = db.session.execute(text(
                "SELECT timestamptz '2026-11-01 05:59:30+00', timestamptz '2026-11-01 06:00:30+00'"
            )).one()
            self.assertNotEqual(start.utcoffset(), end.utcoffset())
            with patch.object(queue, "database_time", return_value=start):
                job = queue.claim()
            self.assertEqual(job.id, job_id)
            with self.subTest("lease"):
                self.assertEqual(job.lease_expires_at.timestamp(), end.timestamp())
            job.lease_expires_at = end
            with self.subTest("still live before rollback"):
                self.assertTrue(queue.live(job, start))
                self.assertFalse(queue.live(job, end))
            with self.subTest("heartbeat"):
                self.assertFalse(queue.fresh_contact(end, start))
            job.state = "succeeded"
            job.lease_expires_at = None
            job.finished_at = end
            db.session.flush()
            with self.subTest("detail"):
                response = self.admin.get(f"/admin/jobs/{job_id}")
                self.assertEqual(response.status_code, 200)
                self.assertIn("60,0 с", response.get_data(as_text=True))
            with self.subTest("journal window"):
                cutoff = db.session.scalar(db.select(
                    db.literal_column("timestamptz '2026-11-01 06:00:30+00'") - ERROR_PERIODS["24h"]
                ))
                self.assertEqual(end.timestamp() - cutoff.timestamp(), 86400)

    def test_worker_contact_and_timing_are_recorded_by_authenticated_requests(self):
        self.assertEqual(self.app.test_client().post("/worker/claim").status_code, 401)
        with self.app.app_context():
            self.assertIsNone(db.session.get(WorkerHeartbeat, 1))
        self.assertEqual(self.worker_post("claim").status_code, 204)
        self.assertIn("На связи".encode(), self.admin.get("/admin/dashboard").data)
        with self.app.app_context():
            heartbeat = db.session.get(WorkerHeartbeat, 1)
            heartbeat.last_seen_at = database_time() - timedelta(seconds=61)
            db.session.commit()
        self.assertIn("Нет свежего сигнала".encode(), self.admin.get("/admin/dashboard").data)

        job_id = self.submit_job()
        claim = self.worker_post("claim").json
        path = f"jobs/{job_id}"
        self.assertIn("Выполняется</dt><dd>1".encode(), self.admin.get("/admin/dashboard").data)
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
        self.assertIn("100,0%".encode(), self.admin.get("/admin/dashboard").data)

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

    def test_monitoring_migration_records_only_proven_first_claims_and_preserves_known_errors(self):
        config = Config(str(ROOT / "alembic.ini"))
        command.downgrade(config, "20261207_03")
        never_claimed, known_error, retried, partial_history, measured = (uuid4() for _ in range(5))
        with self.app.app_context(), db.engine.begin() as connection:
            connection.execute(text(
                "INSERT INTO generation_job (id, owner_id, prompt, last_error, last_error_at) VALUES "
                "(:never_claimed, :owner, 'Synthetic', NULL, NULL), "
                "(:known_error, :owner, 'Synthetic', 'worker_failed', now()), "
                "(:retried, :owner, 'Synthetic', NULL, NULL), "
                "(:partial_history, :owner, 'Synthetic', NULL, now())"
            ), {"never_claimed": never_claimed, "known_error": known_error, "retried": retried,
                "partial_history": partial_history, "owner": self.member_id})
            connection.execute(text(
                "INSERT INTO audit_event (user_id, action, target_type, target_id) "
                "VALUES (:actor, 'crm_job_retried', 'generation_job', :job)"
            ), {"actor": self.admin_id, "job": str(retried)})
        command.upgrade(config, "20261207_04")
        # A measurement recorded before the next migration must survive the update to head.
        with self.app.app_context(), db.engine.begin() as connection:
            measured_at = connection.scalar(text(
                "INSERT INTO generation_job (id, owner_id, prompt, state, attempts, lease_token, "
                "created_at, first_claim_pending, first_started_at, finished_at) "
                "VALUES (:id, :owner, 'Synthetic measured outcome', 'succeeded', 1, :lease, "
                "now() - interval '2 minutes', false, now() - interval '1 minute', now()) RETURNING first_started_at"
            ), {"id": measured, "owner": self.member_id, "lease": uuid4()})
        command.upgrade(config, "head")
        # The four legacy rows share a creation time, so claim them in the queue's ID order.
        started = None
        for expected in sorted((never_claimed, known_error, retried, partial_history)):
            claim = self.worker_post("claim").json
            self.assertEqual(claim["job_id"], str(expected))
            if expected == never_claimed:
                with self.app.app_context():
                    job = db.session.get(GenerationJob, never_claimed)
                    started = job.first_started_at
                    self.assertIsNotNone(started)
                    self.assertGreaterEqual(started, job.created_at)
                    self.assertFalse(job.first_claim_pending)
            self.assertEqual(self.worker_post(f"jobs/{expected}/complete", claim["lease_token"],
                                             data=OBJ, content_type="model/obj").status_code, 204)
        with self.app.app_context():
            entry = GenerationError.query.one()
            self.assertEqual((entry.job_id, entry.code, entry.occurred_at),
                             (known_error, "worker_failed", db.session.get(GenerationJob, known_error).last_error_at))
            for job in GenerationJob.query.all():
                self.assertEqual(job.first_started_at, {never_claimed: started, measured: measured_at}.get(job.id))
                self.assertIsNotNone(job.finished_at)
        self.assertIn("От подачи до первого захвата · замеров: 2".encode(), self.admin.get("/admin/dashboard").data)

    def test_browser_refresh_keeps_filters_page_focus_and_recovers_after_failure(self):
        from playwright.sync_api import expect, sync_playwright

        oldest = UUID(self.submit_job())
        with self.app.app_context():
            now = database_time()
            db.session.get(GenerationJob, oldest).created_at = now - timedelta(minutes=2)
            db.session.add_all(GenerationJob(owner_id=self.member_id, prompt="Synthetic queued job", created_at=now)
                               for _ in range(30))
            foreign_job = uuid4()
            db.session.add(GenerationJob(id=foreign_job, owner_id=self.other_id,
                                         prompt="Synthetic job for a different owner",
                                         created_at=now + timedelta(seconds=1)))
            db.session.add(WorkerHeartbeat(id=1, last_seen_at=now))
            db.session.get(User, self.member_id).display_name = "ДлинноеИмя" * 14
            db.session.commit()

        server = make_server("127.0.0.1", 0, self.app, threaded=True,
                             request_handler=self.request_handler)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"
        session_cookie = self.admin.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
            try:
                context = browser.new_context(service_workers="block")
                context.route("**/*", lambda route: (
                    route.continue_() if route.request.url.startswith(origin + "/") else route.abort()
                ))
                context.add_cookies([{"name": session_cookie.key, "value": session_cookie.value, "url": origin}])
                page = context.new_page()
                dashboard_url = origin + "/admin/dashboard"
                jobs_url = origin + "/admin/jobs?status=queued&page=2"
                detail_url = f"{origin}/admin/jobs/{oldest}"

                def open_view(url):
                    response = page.goto(url)
                    self.assertEqual((response.status, response.url), (200, url))

                # Check each open view in the foreground so Chromium's background
                # timer policy does not compete with the polling deadline.
                open_view(jobs_url)
                pending_filter = page.locator("#status")
                oldest_link = page.get_by_role("link", name=str(oldest))
                expect(oldest_link).to_be_visible()
                pending_filter.select_option("failed")
                pending_filter.focus()
                response = self.worker_post("claim")
                self.assertEqual(response.status_code, 200)
                claim = response.json
                self.assertEqual(claim["job_id"], str(oldest))
                expect(oldest_link).to_have_count(0, timeout=10_000)
                expect(page).to_have_url(jobs_url)
                expect(page.get_by_role("navigation", name="Страницы")).to_contain_text("Страница 2")
                expect(pending_filter).to_have_value("failed")
                expect(pending_filter).to_be_focused()

                open_view(detail_url)
                state = page.locator('[data-refresh-region="summary"] dt').filter(
                    has_text="Статус").locator("xpath=following-sibling::dd[1]")
                expect(state).to_have_text("Выполняется")
                self.assertEqual(self.worker_post(f"jobs/{oldest}/fail", claim["lease_token"]).status_code, 204)
                expect(state).to_have_text("В очереди", timeout=10_000)

                response = self.worker_post("claim")
                self.assertEqual(response.status_code, 200)
                claim = response.json
                self.assertEqual(claim["job_id"], str(oldest))
                open_view(dashboard_url)
                heartbeat = page.locator('[data-refresh-region="heartbeat"]')
                refresh_error = page.locator("[data-refresh-error]")
                expect(heartbeat).to_contain_text("На связи")

                page.evaluate("""() => {
                    const status = document.querySelector("[data-refresh-loading]");
                    window.crmLoadingObserved = false;
                    new MutationObserver(() => {
                        if (status.textContent === "Обновление данных…") window.crmLoadingObserved = true;
                    }).observe(status, {childList: true});
                }""")

                def unavailable(route):
                    route.fulfill(status=503, body="Synthetic refresh failure")

                page.route(dashboard_url, unavailable)
                with page.expect_response(
                    lambda response: response.url == dashboard_url and response.request.resource_type == "fetch"
                    and response.status == 503,
                    timeout=10_000,
                ):
                    with self.app.app_context():
                        db.session.get(WorkerHeartbeat, 1).last_seen_at = database_time() - timedelta(seconds=61)
                        db.session.commit()
                expect(refresh_error).to_contain_text("Показаны последние загруженные данные", timeout=10_000)
                self.assertTrue(page.evaluate("window.crmLoadingObserved"))
                expect(page.locator("[data-refresh-loading]")).to_be_empty()
                expect(heartbeat).to_contain_text("На связи")

                page.unroute(dashboard_url, unavailable)
                expect(heartbeat).to_contain_text("Нет свежего сигнала", timeout=10_000)
                expect(refresh_error).to_be_empty()
                self.assertEqual(self.worker_post(f"jobs/{oldest}/heartbeat", claim["lease_token"]).status_code, 204)
                expect(heartbeat).to_contain_text("На связи", timeout=10_000)

                navigation = page.get_by_role("navigation", name="Разделы CRM")
                menu = page.get_by_role("button", name="Меню")
                for width in (360, 1280):
                    page.set_viewport_size({"width": width, "height": 800})
                    open_view(dashboard_url)
                    expect(page.locator("html")).to_have_attribute("lang", "ru")
                    if width == 360:
                        expect(navigation).to_be_hidden()
                        menu.press("Enter")
                        expect(menu).to_have_attribute("aria-expanded", "true")
                        self.assertEqual(menu.evaluate(
                            "element => getComputedStyle(element).outlineStyle"), "solid")
                        navigation.get_by_role("link", name="Пользователи").press("Escape")
                        expect(navigation).to_be_hidden()
                        expect(menu).to_be_focused()
                        menu.press("Enter")
                    else:
                        expect(menu).to_be_hidden()
                    expect(navigation).to_be_visible()
                    expect(navigation.get_by_role("link", name="Обзор")).to_have_attribute("aria-current", "page")
                    navigation.get_by_role("link", name="Пользователи").click()
                    expect(page.get_by_role("table")).to_be_visible()
                    page.get_by_role("link", name="demo-member").click()
                    expect(page.get_by_text("ДлинноеИмя" * 14)).to_be_visible()
                    expect(page.get_by_label("Тариф клиента")).to_be_visible()
                    expect(page.get_by_label("Новая заметка")).to_be_visible()
                    expect(page.get_by_role("button", name="Создать обращение")).to_be_visible()
                    history = page.get_by_role("table", name="Последние 10 задач пользователя")
                    expect(history).to_be_visible()
                    expect(history.get_by_role("link")).to_have_count(10)
                    expect(history.get_by_role("link", name=str(foreign_job))).to_have_count(0)
                    expect(history.get_by_role("link", name=str(oldest))).to_have_count(0)
                    for path, heading in (
                        ("/admin/jobs", "Задачи генерации"),
                        ("/admin/errors", "Журнал ошибок"),
                        ("/admin/audit", "Журнал аудита"),
                        (f"/admin/jobs/{oldest}", "Задача генерации"),
                    ):
                        open_view(origin + path)
                        expect(page.get_by_role("heading", level=1)).to_have_text(heading)
                        self.assertTrue(page.evaluate(
                            "document.documentElement.scrollWidth <= window.innerWidth"))
                navigation.get_by_role("button", name="Выход из аккаунта").click()
                expect(page).to_have_url(origin + "/")
                page.goto(dashboard_url)
                self.assertTrue(page.url.startswith(origin + "/login?next="))
            finally:
                browser.close()

    def test_error_journal_preserves_attempts_and_filters_persisted_and_elapsed_leases(self):
        journal = "/admin/errors"
        self.assertIn("Ошибок генерации пока нет.".encode(), self.admin.get(journal).data)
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
        self.assertIn("По заданным фильтрам ошибок нет.".encode(),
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
                     "/admin/audit", "/admin/audit?action=crm_job_retried", "/admin/users", self.user_path,
                     "/admin/jobs", "/admin/jobs?status=failed&page=2", f"/admin/jobs/{job_id}",
                     "/admin/tickets", f"/admin/tickets/{ticket_id}"):
            with self.subTest(path=path):
                denied = self.member.get(path)
                self.assertEqual(denied.status_code, 403)
                self.assertIn("Доступ закрыт".encode(), denied.data)
                self.assertNotIn(b'crm-navigation', denied.data)
                self.assertNotIn(b'Synthetic description', denied.data)
                self.assertEqual(self.admin.get(path).status_code, 200)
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
            (f"/admin/tickets/{ticket_id}/messages", {"body": "Synthetic reply"}),
            (f"/admin/tickets/{ticket_id}/status", {"status": "closed"}),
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

    def create_support_ticket(self, subject="My synthetic ticket", body="Initial customer message"):
        response = self.post_form("/account/support", self.member, subject=subject, body=body)
        self.assertEqual(response.status_code, 303)
        return response.location, int(response.location.rsplit("/", 1)[1])

    def test_support_conversation_and_administrative_audit(self):
        self.assertEqual(self.post_form(f"{self.user_path}/notes", body="Private administrator note").status_code, 303)
        path, ticket_id = self.create_support_ticket()
        admin_path = f"/admin/tickets/{ticket_id}"
        self.assertIn(admin_path.encode(), self.admin.get("/admin/tickets?status=open").data)
        self.assertIn(admin_path.encode(), self.admin.get(self.user_path).data)
        self.assertIn(path.encode(), self.member.get("/account/support").data)
        self.assertEqual(self.post_form(admin_path + "/messages", body="Reply from administrator").status_code, 303)
        self.assertIn(b"Reply from administrator", self.member.get(path).data)
        self.assertEqual(self.post_form(path + "/messages", self.member, body="Customer follow-up").status_code, 303)
        customer_card = self.admin.get(self.user_path).data
        self.assertIn('Сообщений: 3'.encode(), customer_card)
        self.assertIn('Открыть обращение'.encode(), customer_card)
        self.assertIn(b'Customer follow-up', customer_card)
        self.assertNotIn(b'Initial customer message', customer_card)
        thread = self.admin.get(admin_path).data
        self.assertLess(thread.index(b"Initial customer message"), thread.index(b"Reply from administrator"))
        self.assertLess(thread.index(b"Reply from administrator"), thread.index(b"Customer follow-up"))
        self.assertNotIn(b"Private administrator note", self.member.get(path).data)
        self.assertEqual(self.post_form(admin_path + "/status", status="in_progress").status_code, 303)
        self.assertIn("В работе".encode(), self.member.get(path).data)
        self.assertEqual(self.post_form(admin_path + "/status", status="closed").status_code, 303)
        self.assertIn("Обращение закрыто".encode(), self.member.get(path).data)
        self.assertEqual(self.post_form(path + "/messages", self.member, body="After close").status_code, 409)
        self.assertEqual(self.post_form(admin_path + "/status", status="in_progress").status_code, 400)
        self.assertEqual(self.post_form(admin_path + "/status", status="open").status_code, 303)
        self.assertEqual(self.post_form(path + "/messages", self.member, body="After reopen").status_code, 303)
        with self.app.app_context():
            ticket = db.session.get(SupportTicket, ticket_id)
            self.assertEqual((ticket.status, ticket.author_id, ticket.author_role), ("open", self.member_id, "customer"))
            messages = SupportMessage.query.order_by(SupportMessage.created_at, SupportMessage.id).all()
            self.assertEqual([(m.author_id, m.author_role, m.body) for m in messages], [
                (self.admin_id, "admin", "Reply from administrator"),
                (self.member_id, "customer", "Customer follow-up"),
                (self.member_id, "customer", "After reopen"),
            ])
            self.assertEqual(ticket.last_message_at, messages[-1].created_at)
            events = AuditEvent.query.filter_by(target_type="support_ticket", target_id=str(ticket_id)).order_by(AuditEvent.id).all()
            self.assertEqual([event.action for event in events], ["crm_ticket_replied", *(["crm_ticket_status_changed"] * 3)])
            self.assertEqual([event.details["status"] for event in events[1:]], ["in_progress", "closed", "open"])
            self.assertTrue(all(event.user_id == self.admin_id and event.created_at for event in events))
            self.assertEqual(events[0].details, {"customer_id": self.member_id})
            self.assertGreaterEqual(events[0].created_at, messages[0].created_at)
        audit_page = self.admin.get("/admin/audit?action=crm_ticket_replied").data
        self.assertIn("Ответ на обращение".encode(), audit_page)
        self.assertNotIn(b"Reply from administrator", audit_page)
        for endpoint in ('/account/support', path):
            page = self.member.get(endpoint).data
            self.assertIn(b'id="account-support-tab" class="tab-btn active"', page)

    def test_support_prevents_cross_owner_access_forged_fields_xss_and_csrf(self):
        markup = '<script>alert("synthetic")</script>'
        path, ticket_id = self.create_support_ticket(markup, markup)
        other = self.sign_in("demo-other")
        admin_path = f"/admin/tickets/{ticket_id}"
        self.assertNotIn(path.encode(), other.get("/account/support").data)
        self.assertEqual(other.get(path).status_code, 404)
        self.assertEqual(self.member.get('/account/support/2147483648').status_code, 404)
        self.assertEqual(other.get(path + "/messages/1").status_code, 404)
        self.assertEqual(self.post_form(path + "/messages", other, body="Unauthorized").status_code, 404)
        self.assertEqual(self.member.post(path + "/messages", data={"body": "No CSRF"}).status_code, 403)
        self.assertEqual(self.admin.post(admin_path + "/messages", data={"body": "No CSRF"}).status_code, 403)
        for field in ("author_id", "customer_id", "author_role", "ticket_id", "message_id"):
            with self.subTest(field=field):
                self.assertEqual(self.post_form(path + "/messages", self.member, body="Forged", **{field: 2}).status_code, 400)
        self.assertEqual(self.post_form("/account/support", self.member, subject="Forged", body="Subject",
                                        customer_id=self.other_id).status_code, 400)
        for subject, body in (("", "Description"), ("x" * 151, "Description"), ("Subject", "x" * 2001), ("Subject", " \u00a0")):
            with self.subTest(subject_length=len(subject), body_length=len(body)):
                self.assertEqual(self.post_form("/account/support", self.member, subject=subject, body=body).status_code, 400)
        for body in ("", "x" * 2001, "bad\u202e"):
            self.assertEqual(self.post_form(path + "/messages", self.member, body=body).status_code, 400)
        invalid = self.post_form(path + "/messages", self.member, body=markup + "\u202e")
        self.assertIn(b"&lt;script&gt;", invalid.data)
        self.assertNotIn(markup.encode(), invalid.data)
        self.assertEqual(self.post_form(path + "/messages", self.member, body=markup).status_code, 303)
        for client, url in ((self.member, path), (self.admin, admin_path)):
            display = client.get(url).data
            self.assertIn(b"&lt;script&gt;", display)
            self.assertNotIn(markup.encode(), display)
        with self.app.app_context():
            self.assertEqual(SupportTicket.query.count(), 1)
            self.assertEqual(SupportMessage.query.one().author_id, self.member_id)

    def test_audit_follows_ticket_writes_when_requests_start_in_reverse_order(self):
        import crm as crm_module

        _, ticket_id = self.create_support_ticket()
        path = f"/admin/tickets/{ticket_id}"
        second = self.sign_in("demo-admin")
        started, proceed = Event(), Event()
        get_ticket = crm_module.get_ticket

        def delay_first_read(*args, **kwargs):
            # The request guard already started a transaction to read the administrator.
            if not started.is_set():
                started.set()
                self.assertTrue(proceed.wait(10))
            return get_ticket(*args, **kwargs)

        with (ThreadPoolExecutor(max_workers=1) as pool,
              patch.object(crm_module, "get_ticket", side_effect=delay_first_read)):
            close = pool.submit(self.post_form, path + "/status", second, status="closed")
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.post_form(path + "/status", status="in_progress").status_code, 303)
            finally:
                proceed.set()
            self.assertEqual(close.result(timeout=10).status_code, 303)
        with self.app.app_context():
            self.assertEqual(db.session.get(SupportTicket, ticket_id).status, "closed")
            events = AuditEvent.query.order_by(AuditEvent.created_at.desc(), AuditEvent.id.desc()).all()
            self.assertEqual([event.details["status"] for event in events], ["closed", "in_progress"])

    def test_concurrent_close_and_customer_reply_are_serialized(self):
        import crm as crm_module

        path, ticket_id = self.create_support_ticket()
        close = f"/admin/tickets/{ticket_id}/status"
        locked, proceed = Event(), Event()
        apply_status = crm_module.change_status

        def finish_close(ticket):
            locked.set()
            self.assertTrue(proceed.wait(10))
            return apply_status(ticket)

        with (self.app.app_context(), ThreadPoolExecutor(max_workers=2) as pool,
              patch.object(crm_module, "change_status", side_effect=finish_close)):
            closing = pool.submit(self.post_form, close, self.admin, status="closed")
            try:
                self.assertTrue(locked.wait(5))
                replying = pool.submit(self.post_form, path + "/messages", self.member, body="Concurrent customer message")
                # PostgreSQL must actually block the reply's row read behind the close request.
                with db.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as observer:
                    blocked = False
                    deadline = monotonic() + 5
                    while not blocked and not replying.done() and monotonic() < deadline:
                        blocked = observer.scalar(text(
                            "SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE datname=current_database() "
                            "AND wait_event_type='Lock' AND query LIKE '%support_ticket%' AND query LIKE '%FOR UPDATE%')"
                        ))
                        if not blocked:
                            sleep(.05)
                self.assertTrue(blocked)
            finally:
                proceed.set()
            self.assertEqual(closing.result(timeout=10).status_code, 303)
            self.assertEqual(replying.result(timeout=10).status_code, 409)
            self.assertEqual(db.session.get(SupportTicket, ticket_id).status, "closed")
            self.assertEqual(SupportMessage.query.count(), 0)
            self.assertEqual(AuditEvent.query.filter_by(action="crm_ticket_status_changed").one().details["status"], "closed")

    def test_support_list_filters_and_pages_tickets_without_changing_client_visibility(self):
        path, own_id = self.create_support_ticket("Visible client ticket")
        with self.app.app_context():
            db.session.add_all(SupportTicket(customer_id=self.other_id, author_id=self.admin_id,
                                             subject=f"Other closed ticket {index}", body="Synthetic description",
                                             status="closed") for index in range(31))
            db.session.commit()
        first = self.admin.get("/admin/tickets?status=closed")
        second = self.admin.get("/admin/tickets?status=closed&page=2")
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(first.data.count(b'href="/admin/tickets/'), 30)
        self.assertEqual(second.data.count(b'href="/admin/tickets/'), 1)
        self.assertIn(b'page=2&amp;status=closed', first.data)
        self.assertNotIn(f'href="/admin/tickets/{own_id}"'.encode(), first.data + second.data)
        self.assertEqual(self.admin.get("/admin/tickets?status=unknown").status_code, 400)
        owner_list = self.member.get("/account/support").data
        self.assertIn(path.encode(), owner_list)
        self.assertNotIn(b"Other closed ticket", owner_list)

    def test_support_migration_keeps_legacy_details_and_persists_new_conversation(self):
        config = Config(str(ROOT / "alembic.ini"))
        command.downgrade(config, "20261207_05")
        with self.app.app_context(), db.engine.begin() as connection:
            legacy = connection.execute(text(
                "INSERT INTO support_ticket (customer_id, author_id, subject, body, status, created_at) "
                "VALUES (:owner, :actor, 'Legacy support', 'Legacy opening message', 'closed', "
                "'2026-01-02T03:04:05+00:00') RETURNING id, created_at"
            ), {"owner": self.member_id, "actor": self.admin_id}).one()
        command.upgrade(config, "head")
        command.check(config)
        with self.app.app_context():
            ticket = db.session.get(SupportTicket, legacy.id)
            self.assertEqual((ticket.customer_id, ticket.author_id, ticket.author_role, ticket.subject, ticket.body,
                              ticket.status, ticket.created_at, ticket.last_message_at),
                             (self.member_id, self.admin_id, "admin", "Legacy support", "Legacy opening message",
                              "closed", legacy.created_at, legacy.created_at))
        detail = f"/account/support/{legacy.id}"
        self.assertEqual(self.post_form(f"/admin/tickets/{legacy.id}/status", status="open").status_code, 303)
        self.assertEqual(self.post_form(detail + "/messages", self.member, body="Persisted follow-up").status_code, 303)
        with self.assertRaisesRegex(RuntimeError, "cannot be represented"):
            command.downgrade(config, "20261207_05")
        with self.app.app_context():
            db.engine.dispose()
        spec = importlib.util.spec_from_file_location("structo_crm_restarted", ROOT / "app.py")
        restarted = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(restarted)
        with restarted.app.app_context():
            self.addCleanup(db.engine.dispose)
        self.app = restarted.app
        display = self.sign_in("demo-member").get(detail).data
        self.assertIn(b"Legacy opening message", display)
        self.assertIn(b"Persisted follow-up", display)
        self.assertIn("Открыто".encode(), display)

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
        self.assertTrue("Открыть обращение повторно".encode() in self.admin.get(self.user_path).data, "Closed ticket cannot be reopened.")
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
        journal = self.admin.get("/admin/audit").data
        for action, label in (
            ("crm_tariff_assigned", "Назначение тарифа"),
            ("crm_note_added", "Добавление заметки"),
            ("crm_ticket_opened", "Создание обращения"),
            ("crm_ticket_status_changed", "Смена статуса обращения"),
        ):
            self.assertIn(f'data-action="{action}">{label}</span>'.encode(), journal)
        self.assertIn(b"previous_tariff_id", journal)
        self.assertIn(b"previous_status", journal)
        self.assertNotIn(b"Synthetic description", journal)

    def test_audit_journal_filters_pages_and_only_exposes_safe_typed_details(self):
        job_id = self.submit_job()
        with self.app.app_context():
            db.session.add_all(AuditEvent(
                user_id=self.admin_id, action="crm_job_retried", target_type="generation_job", target_id=job_id,
                details={"previous_attempts": 3, "last_error": "worker_failed", "token": "synthetic-token"},
            ) for _ in range(30))
            db.session.add(AuditEvent(
                user_id=self.admin_id, action="crm_job_retried", target_type="generation_job", target_id=job_id,
                details={"previous_attempts": ["synthetic-nested"], "last_error": "<script>synthetic</script>"},
            ))
            db.session.add(AuditEvent(action="legacy_action", details={"secret": "synthetic-legacy-secret"}))
            db.session.commit()
        filters = {"actor": self.admin_id, "action": "crm_job_retried", "target_type": "generation_job",
                   "target_id": job_id, "period": "24h"}
        first = self.admin.get("/admin/audit", query_string=filters)
        second = self.admin.get("/admin/audit", query_string={**filters, "page": 2})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        action_cell = 'data-action="crm_job_retried">Повтор генерации</span>'.encode()
        self.assertEqual(first.data.count(action_cell), 30)
        self.assertEqual(second.data.count(action_cell), 1)
        self.assertIn(f"page=2&amp;actor={self.admin_id}".encode(), first.data)
        self.assertIn(b"demo-admin", first.data)
        self.assertIn(b"<time datetime=", first.data)
        self.assertIn('<dt><span data-field="previous_attempts">Попыток до повтора</span></dt><dd>3</dd>'.encode(), first.data)
        self.assertIn(('Последняя ошибка</span></dt><dd><span class="badge badge-failed" '
                       'data-code="worker_failed">Сбой GPU-воркера</span></dd>').encode(), first.data)
        unfiltered = self.admin.get("/admin/audit").data
        self.assertIn("<td>Недоступен</td>".encode(), unfiltered)
        for value in (b"synthetic-token", b"synthetic-nested", b"synthetic-legacy-secret", b"synthetic</script>"):
            self.assertNotIn(value, unfiltered + first.data + second.data)

    def test_customer_form_errors_keep_context_and_unicode_round_trips(self):
        notes = f"{self.user_path}/notes"
        tickets = f"{self.user_path}/tickets"
        subject = "<b>Crème\u00a0👩🏽‍💻</b>"
        body = "👨‍👩‍👧‍👦\u00a0<em>Résumé</em>\nSecond line"
        invalid = self.post_form(tickets, subject=subject, body=body + "\u202e")
        self.assertEqual(invalid.status_code, 400)
        self.assertIn(b'id="description-error"', invalid.data)
        self.assertIn("недопустимые управляющие символы или символы форматирования".encode(), invalid.data)
        self.assertIn(subject.replace("<", "&lt;").replace(">", "&gt;").encode(), invalid.data)
        self.assertIn(b"&lt;em&gt;", invalid.data)
        self.assertNotIn(b'id="subject-error"', invalid.data)
        long_note = body + ("x" * 2000)
        invalid_note = self.post_form(notes, body=long_note)
        self.assertEqual(invalid_note.status_code, 400)
        self.assertIn(b'id="note-error"', invalid_note.data)
        self.assertIn("от 1 до 2000 символов".encode(), invalid_note.data)
        self.assertIn(b"x" * 2000, invalid_note.data)
        with self.app.app_context():
            self.assertEqual(CustomerNote.query.count(), 0)
            self.assertEqual(SupportTicket.query.count(), 0)
            self.assertEqual(AuditEvent.query.count(), 0)
        self.assertEqual(self.post_form(tickets, subject=subject, body=body.replace("\n", "\r\n")).status_code, 303)
        self.assertEqual(self.post_form(notes, body=body).status_code, 303)
        with self.app.app_context():
            ticket = SupportTicket.query.one()
            self.assertEqual((ticket.subject, ticket.body), (subject, body))
            self.assertEqual(CustomerNote.query.one().body, body)
            self.assertEqual(AuditEvent.query.count(), 2)
        detail = self.admin.get(self.user_path).data
        self.assertIn(b"&lt;em&gt;", detail)
        self.assertNotIn(b"<em>R", detail)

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
        self.assertTrue("Воркер сообщил об ошибке генерации или проверки результата.".encode() in detail,
                        "Job detail is missing the worker error.")
        self.assertTrue("Повторить генерацию".encode() in detail, "Failed job is missing the retry action.")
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
        journal = self.admin.get("/admin/audit", query_string={"target_id": job_id}).data
        self.assertIn('data-action="crm_job_retried">Повтор генерации</span>'.encode(), journal)
        self.assertIn(('Последняя ошибка</span></dt><dd><span class="badge badge-failed" '
                       'data-code="worker_failed">Сбой GPU-воркера</span></dd>').encode(), journal)
        self.assertIn(f'<dt><span data-field="previous_attempts">Попыток до повтора</span></dt><dd>{MAX_ATTEMPTS}</dd>'.encode(), journal)
        claim = self.worker_post("claim").json
        self.assertEqual((claim["job_id"], claim["attempt"]), (job_id, 1))
        self.assertEqual(self.worker_post("claim").status_code, 204)

    def test_conflicting_html_retry_refreshes_the_job_without_resubmitting(self):
        job_id = self.submit_job()
        path = f"/admin/jobs/{job_id}"
        for _ in range(MAX_ATTEMPTS):
            claim = self.worker_post("claim").json
            self.assertEqual(self.worker_post(f"jobs/{job_id}/fail", claim["lease_token"]).status_code, 204)
        second = self.sign_in("demo-admin")
        self.assertEqual(self.post_form(path + "/retry").status_code, 303)
        conflict = self.post_form(path + "/retry", second)
        self.assertEqual(conflict.status_code, 409)
        html = conflict.get_data(as_text=True)
        self.assertIn("Повторить можно только задачу с ошибкой.", html)
        self.assertIn(f'data-crm-refresh="{path}"', html)
        self.assertIn('data-refresh-visibility hidden', html)
        self.assertIn("js/crm-refresh.js", html)
        self.assertEqual(self.worker_post("claim").status_code, 200)
        updated = second.get(path).get_data(as_text=True)
        self.assertIn("Выполняется", updated)
        self.assertNotIn("Повторить можно только задачу с ошибкой.", updated)
        with self.app.app_context():
            self.assertEqual(AuditEvent.query.filter_by(action="crm_job_retried").count(), 1)

    def test_expired_final_lease_is_visible_and_retryable(self):
        job_id = self.submit_job()
        self.assertEqual(self.worker_post("claim").status_code, 200)
        with self.app.app_context():
            job = db.session.get(GenerationJob, UUID(job_id))
            job.attempts = MAX_ATTEMPTS
            job.lease_expires_at = db.func.clock_timestamp() - text("interval '1 second'")
            db.session.commit()
        path = f"/admin/jobs/{job_id}"
        self.assertTrue("Время захвата задачи истекло".encode() in self.admin.get(path).data, "Job detail is missing the lease expiry.")
        with self.app.app_context():
            self.assertEqual(db.session.get(GenerationJob, UUID(job_id)).state, "running")
            self.assertEqual(AuditEvent.query.count(), 0)
        self.assertEqual(self.post_form(path + "/retry").status_code, 303)
        with self.app.app_context():
            self.assertEqual(db.session.get(GenerationJob, UUID(job_id)).last_error, "lease_expired")
            self.assertEqual(AuditEvent.query.one().details["last_error"], "lease_expired")
        self.assertEqual(self.post_form(f"/admin/jobs/{uuid4()}/retry").status_code, 404)

    def test_owner_submit_and_admin_retry_share_one_active_slot(self):
        with self.app.app_context():
            failed = GenerationJob(owner_id=self.member_id, prompt='Synthetic failure', state='failed')
            db.session.add(failed)
            db.session.flush()
            failed_id = str(failed.id)
            db.session.commit()
        path = f'/admin/jobs/{failed_id}/retry'
        start = Barrier(2, timeout=10)

        def send(client, endpoint, data):
            start.wait()
            return client.post(endpoint, json=data, headers={'X-CSRF-Token': client.get_cookie('structo_csrf').value})

        with ThreadPoolExecutor(max_workers=2) as pool:
            admin = pool.submit(send, self.admin, path, {})
            user = pool.submit(send, self.member, '/generate_model', {'prompt': 'Concurrent new generation'})
            admin, user = admin.result(timeout=15), user.result(timeout=15)
        self.assertIn((admin.status_code, user.status_code), ((303, 409), (409, 202)))
        denied = admin if admin.status_code == 409 else user
        self.assertEqual(denied.json['code'], 'active_job_exists')
        current = self.member.get('/generation_current').json
        self.assertTrue(current['active'])
        expected = failed_id if admin.status_code == 303 else user.json['job_id']
        self.assertEqual(current['job']['job_id'], expected)
        with self.app.app_context():
            self.assertEqual(GenerationJob.query.filter_by(owner_id=self.member_id, state='queued').count(), 1)
            self.assertEqual(AuditEvent.query.filter_by(action='crm_job_retried').count(), int(admin.status_code == 303))
