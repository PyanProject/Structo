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

    def test_user_action_links_keep_text_contrast_in_interactive_states(self):
        self.page.goto(self.origin + "/generate")
        self.page.locator("#account-link").click()
        self.page.locator("#login-username").fill("browser-demo")
        self.page.locator("#login-password").fill(PASSWORD)
        with self.page.expect_response(lambda response: response.url == self.origin + "/auth") as login:
            self.page.locator("#login-button").click()
        self.assertEqual(login.value.status, 200)
        expect(self.page.locator("#account-link")).to_have_attribute("data-authenticated", "true")

        cdp = self.page.context.new_cdp_session(self.page)
        cdp.send("DOM.enable")
        cdp.send("CSS.enable")
        states = (
            [], ["hover"], ["focus"], ["focus", "focus-visible"], ["active"],
            ["hover", "focus", "focus-visible"], ["hover", "active"], ["focus", "focus-visible", "active"],
        )
        for scheme in ("dark", "light"):
            self.page.emulate_media(color_scheme=scheme)
            for path, selector in (("/generate", "#account-link"), ("/generate", "#profile-button"),
                                   ("/account", ".model-actions a.user-action")):
                self.page.goto(self.origin + path)
                if selector == "#profile-button":
                    self.page.locator("#account-link").click()
                link = self.page.locator(selector)
                expect(link).to_be_visible()
                root = cdp.send("DOM.getDocument")["root"]["nodeId"]
                node = cdp.send("DOM.querySelector", {"nodeId": root, "selector": selector})["nodeId"]
                for state in states:
                    cdp.send("CSS.forcePseudoState", {"nodeId": node, "forcedPseudoClasses": state})
                    ratio = link.evaluate(r"""async element => {
                        const style = getComputedStyle(element);
                        // Flush the new style, then wait for the color transition to finish.
                        void style.color;
                        await Promise.all(element.getAnimations().map(animation => animation.finished));
                        const luminance = color => {
                            const [r, g, b] = color.match(/\d+(?:\.\d+)?/g).map(channel => {
                                const value = Number(channel) / 255;
                                return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
                            });
                            return 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        };
                        if (style.backgroundImage !== 'none') return 0;
                        const foreground = luminance(style.webkitTextFillColor);
                        let backgroundStyle = style;
                        for (let parent = element.parentElement;
                             parent && backgroundStyle.backgroundColor === 'rgba(0, 0, 0, 0)';
                             parent = parent.parentElement) {
                            backgroundStyle = getComputedStyle(parent);
                        }
                        const background = luminance(backgroundStyle.backgroundColor);
                        return (Math.max(foreground, background) + 0.05)
                            / (Math.min(foreground, background) + 0.05);
                    }""")
                    with self.subTest(scheme=scheme, selector=selector, state=state):
                        self.assertGreaterEqual(ratio, 4.5)

    def test_invalid_legacy_obj_shows_an_error_in_preview_and_full_view(self):
        with app.app_context():
            user = User.query.filter_by(username="browser-demo").one()
            source = user_artifact_directory(user) / "_invalid.obj"
            source.write_bytes(b"v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        self.addCleanup(source.unlink)
        self.page.goto(self.origin + "/login?next=/account")
        self.page.locator("#login-username").fill("browser-demo")
        self.page.locator("#login-password").fill(PASSWORD)
        self.page.locator("#login-button").click()
        expect(self.page).to_have_url(self.origin + "/account")

        card = self.page.locator(".model-card").filter(has_text="_invalid")
        model_url = self.origin + "/models/_invalid.obj"
        with self.page.expect_response(lambda response: response.url == model_url) as preview:
            card.locator("button[aria-expanded]").click()
        self.assertEqual(preview.value.status, 200)
        expect(card.locator(".preview-status")).to_have_text("Не удалось загрузить предпросмотр.")
        expect(card.locator("canvas")).to_have_count(0)

        card.locator('a[href^="/view_model"]').click()
        expect(self.page.locator("#model-load-status")).to_have_text("Не удалось загрузить модель.")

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
