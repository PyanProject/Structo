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
from app import auth_attempts, user_artifact_directory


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
        self.enterContext(patch.dict(auth_attempts, clear=True))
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

    def test_prompt_guide_preserves_advice_when_switching_language(self):
        self.page.set_viewport_size({"width": 375, "height": 740})
        with self.page.expect_response(lambda response: response.url == self.origin + "/set_language"
                                       and response.request.method == "GET"):
            self.page.goto(self.origin + "/prompt_guide")
        description = self.page.locator("#guide-description")
        advice = self.page.locator(".feature-text").last
        examples = self.page.locator(".example-text")
        expect(description).to_contain_text("одной короткой фразой")
        expect(advice).to_contain_text("Попробуйте английский промпт")
        expect(examples.nth(1)).to_have_text("Красная керамическая кружка с одной ручкой")

        with self.page.expect_response(lambda response: response.url == self.origin + "/set_language"
                                       and response.request.method == "POST") as switched:
            self.page.get_by_role("button", name="EN", exact=True).click()
        self.assertEqual(switched.value.status, 200)
        expect(description).to_contain_text("short phrase")
        expect(examples.nth(1)).to_have_text("a red ceramic mug with one loop handle")
        self.page.reload()
        expect(self.page.locator("html")).to_have_attribute("lang", "en")
        expect(advice).to_contain_text("Try an English prompt")
        self.assertTrue(self.page.evaluate("document.documentElement.scrollWidth === innerWidth"))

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
        expect(self.page.locator("#generator-status")).to_have_text("Генератор пока недоступен. Задачи можно добавить в очередь.")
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

    def test_mobile_login_long_username_and_denied_page(self):
        username = '<synthetic-name>' + 'W' * 110
        with app.app_context():
            db.session.add(User(username=username, email='long-browser@example.invalid',
                                password=generate_password_hash(PASSWORD, method='pbkdf2:sha256')))
            db.session.commit()
        self.page.set_viewport_size({"width": 340, "height": 740})
        response = self.page.goto(self.origin + "/admin/dashboard")
        self.assertEqual(response.status, 200)
        expect(self.page).to_have_url(self.origin + '/login?next=/admin/dashboard')
        expect(self.page.get_by_role('link', name='Structo', exact=True)).to_be_visible()
        expect(self.page.get_by_role('link', name='На главную')).to_have_attribute('href', '/')
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth === document.documentElement.clientWidth'))
        self.page.locator('#login-username').fill(username)
        self.page.locator('#login-password').fill('incorrect')
        self.page.locator('#login-button').click()
        expect(self.page.locator('#login-status')).to_have_text('Неверный логин или пароль.')
        self.page.locator('#login-password').fill(PASSWORD)
        with self.page.expect_response(lambda response: response.url == self.origin + '/admin/dashboard') as denied:
            self.page.locator('#login-button').click()
        self.assertEqual(denied.value.status, 403)
        expect(self.page.get_by_role('heading', name='Доступ закрыт')).to_be_visible()
        expect(self.page.locator('#crm-navigation')).to_have_count(0)
        self.page.goto(self.origin + '/generate')
        button = self.page.locator('#account-link')
        expect(button).to_have_text(username)
        expect(button.locator('*')).to_have_count(0)
        self.assertTrue(button.evaluate('(element) => element.scrollWidth > element.clientWidth'))
        widths = self.page.evaluate('''() => {
            const {scrollWidth, clientWidth} = document.documentElement;
            const overflow = [...document.querySelectorAll('body *')].filter(element =>
                element.getBoundingClientRect().right > clientWidth + 1).map(element =>
                [element.tagName, element.id, element.getBoundingClientRect().right]).slice(0, 12);
            return {scrollWidth, clientWidth, overflow};
        }''')
        self.assertEqual(widths['scrollWidth'], widths['clientWidth'], widths)
        self.page.keyboard.press('Tab')
        button.focus()
        expect(self.page.locator('.account-name-tooltip')).to_be_visible()
        self.page.keyboard.press('Enter')
        expect(button).to_have_attribute('aria-expanded', 'true')
        expect(self.page.locator('.account-name-full')).to_have_text(username)
        menu = self.page.locator('#user-menu .user-action')
        self.assertEqual(menu.nth(0).bounding_box()['height'], menu.nth(1).bounding_box()['height'])
        self.assertEqual(menu.nth(0).bounding_box()['width'], menu.nth(1).bounding_box()['width'])
        self.page.keyboard.press('Escape')
        expect(button).to_have_attribute('aria-expanded', 'false')

    def test_prompt_uses_dark_paint_with_native_chromium_autofill(self):
        self.page.goto(self.origin + '/generate')
        prompt = self.page.locator('#search-input')
        style = "element => { const s = getComputedStyle(element); return [s.backgroundColor, s.webkitTextFillColor, s.boxShadow]; }"
        self.assertEqual(prompt.evaluate(style)[:2], ['rgb(30, 30, 30)', 'rgb(240, 240, 240)'])
        prompt.fill('Manual synthetic prompt')
        expect(prompt).to_be_focused()
        self.assertEqual(prompt.evaluate(style)[:2], ['rgb(30, 30, 30)', 'rgb(240, 240, 240)'])
        # A synthetic address form makes Chrome's actual autofill engine apply its native paint to this field.
        prompt.evaluate('''element => {
            const form = document.createElement('form');
            element.before(form);
            form.autocomplete = 'on';
            element.autocomplete = 'address-line1';
            element.name = 'line1';
            element.value = '';
            form.append(element);
            for (const [name, hint] of [['city', 'address-level2'], ['zip', 'postal-code']]) {
                const field = document.createElement('input');
                field.name = name;
                field.autocomplete = hint;
                form.append(field);
            }
        }''')
        cdp = self.page.context.new_cdp_session(self.page)
        cdp.send('Autofill.enable')
        root = cdp.send('DOM.getDocument')['root']['nodeId']
        node = cdp.send('DOM.querySelector', {'nodeId': root, 'selector': '#search-input'})['nodeId']
        field = cdp.send('DOM.describeNode', {'nodeId': node})['node']['backendNodeId']
        prompt.focus()
        cdp.send('Autofill.trigger', {'fieldId': field, 'address': {'fields': [
            {'name': 'ADDRESS_HOME_LINE1', 'value': 'Synthetic blue sphere'},
            {'name': 'ADDRESS_HOME_CITY', 'value': 'Testville'},
            {'name': 'ADDRESS_HOME_ZIP', 'value': '12345'},
        ]}})
        expect(prompt).to_have_value('Synthetic blue sphere')
        self.assertTrue(prompt.evaluate("element => element.matches(':-webkit-autofill')"))
        for disabled in (False, True):
            prompt.evaluate('(element, disabled) => element.disabled = disabled', disabled)
            _, color, shadow = prompt.evaluate(style)
            self.assertEqual(color, 'rgb(240, 240, 240)')
            self.assertIn('rgb(30, 30, 30)', shadow)
            self.assertIn('inset', shadow)


if __name__ == "__main__":
    unittest.main()
