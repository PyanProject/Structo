import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright
from werkzeug.security import generate_password_hash
from werkzeug.serving import make_server

from test_secure_baseline import DownloadedFile, OBJ, PASSWORD, User, app, db, init_local_db
from app import user_artifact_directory


class BrowserSecureBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        werkzeug_log = logging.getLogger("werkzeug")
        previous_level = werkzeug_log.level
        werkzeug_log.setLevel(logging.ERROR)
        cls.addClassCleanup(werkzeug_log.setLevel, previous_level)
        temporary = cls.enterClassContext(TemporaryDirectory())
        cls.enterClassContext(patch.dict(app.config, {"ARTIFACT_ROOT": Path(temporary).resolve() / "artifacts"}))
        with app.app_context():
            if db.engine.url.database is not None:
                raise RuntimeError("Browser checks require a disposable in-memory database")
            cls.addClassCleanup(db.engine.dispose)
            init_local_db()
            user = User(
                username="browser-demo", email="browser-demo@example.invalid",
                password=generate_password_hash(PASSWORD, method="pbkdf2:sha256"),
            )
            db.session.add(user)
            db.session.flush()
            directory = user_artifact_directory(user) / "converted"
            directory.mkdir(parents=True)
            (directory / "demo_obj.obj").write_bytes(OBJ)
            db.session.add(DownloadedFile(user_id=user.id, filename="demo_obj.obj", prompt="<strong>synthetic model</strong>"))
            db.session.commit()
        server = make_server("127.0.0.1", 0, app)
        cls.addClassCleanup(server.server_close)
        thread = Thread(target=server.serve_forever)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)
        cls.origin = f"http://127.0.0.1:{server.server_port}"

        playwright = cls.enterClassContext(sync_playwright())
        cls.browser = playwright.chromium.launch(channel=os.environ.get("STRUCTO_BROWSER_CHANNEL", "chrome"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        context = self.browser.new_context(service_workers="block")
        self.addCleanup(context.close)
        context.route("**/*", lambda route: (
            route.continue_() if route.request.url.startswith(self.origin + "/") else route.abort()
        ))
        self.page = context.new_page()

    def test_landing_previews_decode_under_csp(self):
        response = self.page.goto(self.origin + "/")
        self.assertIn("img-src 'self' data: blob:", response.headers["content-security-policy"])
        for selector in ("#model-preview-img", "#demo-preview-img"):
            with self.subTest(selector=selector):
                image = self.page.locator(selector)
                expect(image).to_be_visible()
                self.assertEqual(image.evaluate("async image => { await image.decode(); return image.naturalWidth; }"), 720)
        expect(self.page.locator(".model-preview .stat-value")).to_have_text(["3D", "AI"])
        expect(self.page.locator('a[href^="mailto:"]')).to_have_count(0)
        self.page.locator('button[data-action="language-en"]').click()
        expect(self.page.locator(".model-preview .stat-label")).to_have_text(["Format", "Generation"])
        expect(self.page.locator(".footer-links-column h3")).to_have_text(["Company", "Resources"])

    def test_local_controls_and_stored_model_text_under_csp(self):
        self.page.goto(self.origin + "/")
        self.page.locator("#hero-generate-button").click()
        expect(self.page).to_have_url(self.origin + "/generate")
        self.page.locator("#account-link").click()
        self.page.locator("#login-username").fill("browser-demo")
        self.page.locator("#login-password").fill(PASSWORD)
        with self.page.expect_response(lambda response: response.url == self.origin + "/auth") as login:
            self.page.locator("#login-button").click()
        self.assertEqual(login.value.status, 200)
        self.page.goto(self.origin + "/account")
        expect(self.page.locator('a[href^="mailto:"]')).to_have_count(0)
        name = self.page.locator(".model-name")
        expect(name).to_have_text("<strong>synthetic model</strong>")
        expect(name.locator("strong")).to_have_count(0)
        self.page.locator('button[data-action="account-language-en"]').click()
        expect(self.page.locator(".account-title")).to_have_text("My Account")

    def test_generator_requires_sign_in_and_stops_progress(self):
        self.page.goto(self.origin + "/generate")
        expect(self.page.locator("#generator-status")).to_contain_text("ещё не связывался")
        self.page.locator("#search-input").fill("synthetic blue cube")
        button = self.page.locator("#generate-button")
        with self.page.expect_response(lambda response: response.url == self.origin + "/generate_model") as result:
            button.click()
        response = result.value
        self.assertEqual(response.status, 401)
        message = response.json()["message"]
        self.assertTrue(message)
        error = self.page.locator("#error-message")
        expect(error).to_have_text(message)
        expect(error).to_be_visible()
        expect(self.page.locator("#progress-container")).to_be_hidden()
        expect(self.page.locator("#progress-text")).to_have_text("")
        expect(button).to_be_enabled()


if __name__ == "__main__":
    unittest.main()
