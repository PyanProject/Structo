import hashlib
import hmac
import logging
import os
import re
import stat
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from pathlib import Path, PureWindowsPath
from secrets import token_hex
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_file, session, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.engine import URL
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.serving import WSGIRequestHandler

from model_converter import ModelConverter


app = Flask(__name__, instance_relative_config=True, static_folder=None)
STATIC_ROOT = Path(app.root_path) / "static"
secret_key = os.environ.get("STRUCTO_SECRET_KEY") or token_hex(32)
if len(secret_key.encode()) < 32:
    raise RuntimeError("STRUCTO_SECRET_KEY должен содержать не менее 32 байт")
app.config.update(
    SECRET_KEY=secret_key,
    TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
    SESSION_COOKIE_NAME="structo_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("STRUCTO_SECURE_COOKIES") == "1",
    SESSION_REFRESH_EACH_REQUEST=False,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    MAX_CONTENT_LENGTH=16 * 1024,
    SQLALCHEMY_ENGINE_OPTIONS={"hide_parameters": True},
    ARTIFACT_ROOT=Path(app.instance_path) / "artifacts",
)

# Only a separate local development database is supported in this baseline.
local_db = os.environ.get("STRUCTO_LOCAL_DB")
if local_db:
    db_file = Path(local_db).resolve()
    backup = Path(app.instance_path) / "users.db"
    if db_file == backup.resolve() or (db_file.exists() and backup.exists() and db_file.samefile(backup)):
        raise RuntimeError("Выберите отдельный SQLite-файл для разработки")
    app.config["SQLALCHEMY_DATABASE_URI"] = URL.create("sqlite", database=str(db_file))
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite://"

    # In-memory SQLite shares one connection across Flask-SQLAlchemy sessions.
    # Hold the lock through Flask's teardown, when the session is rolled back or closed.
    memory_request_lock = Lock()
    flask_wsgi_app = app.wsgi_app

    def serialized_wsgi_app(environ, start_response):
        with memory_request_lock:
            return flask_wsgi_app(environ, start_response)

    app.wsgi_app = serialized_wsgi_app

db = SQLAlchemy(app)
AUTH_LIMIT = 5
AUTH_WINDOW_SECONDS = 60
auth_attempts = defaultdict(deque)
auth_attempts_lock = Lock()
active_sessions = {}
active_sessions_lock = Lock()
DUMMY_PASSWORD_HASH = generate_password_hash(token_hex(32), method="pbkdf2:sha256")
MODEL_STEM = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,139}")
CONVERTED_EXTENSIONS = {item["extension"] for item in ModelConverter.SUPPORTED_FORMATS.values()}
PUBLIC_ASSETS = {
    "account.js", "scripts.js", "styles.css", "subscriptions.js", "subscriptions.css",
    "css/generator.css", "css/prompt_guide.css", "js/CustomOBJLoader.js", "js/prompt_guide.js", "js/structo.js",
    "pictures/mfavicon.ico", "vendor/three.min.js", "vendor/OrbitControls.js", "vendor/OBJLoader.js",
    "pictures/model-preview.svg", "pictures/demo-preview.svg",
}


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    confirmed = db.Column(db.Integer, default=0)
    confirmation_code = db.Column(db.Integer, default=0)
    display_name = db.Column(db.String(150))
    subscription = db.Column(db.Integer, default=1)


class DownloadedFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    filename = db.Column(db.String(150), nullable=False)
    prompt = db.Column(db.String(500))
    download_time = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))


class ArtifactNamespace(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    token = db.Column(db.String(32), nullable=False)


def init_local_db():
    db.create_all()
    # Keep the namespace with the database, including when its file is moved.
    # Replacing a database at the same path creates a new namespace.
    table = ArtifactNamespace.__table__
    statement = insert(table).values(id=1, token=token_hex(16)).on_conflict_do_nothing(
        index_elements=[table.c.id],
    )
    with db.engine.begin() as connection:
        connection.execute(statement)


def json_object():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400, description="Ожидается JSON-объект")
    return data


def session_signature(password_hash):
    return hmac.digest(app.secret_key.encode(), password_hash.encode(), hashlib.sha256).hex()


def reset_session_cookie():
    lang = session.get("lang", "ru")
    session.clear()
    session["lang"] = lang
    session["csrf_token"] = token_hex(32)


def clear_session():
    with active_sessions_lock:
        active_sessions.pop(session.get("auth_id"), None)
    reset_session_cookie()


def sign_in(user, remember):
    clear_session()
    auth_id = token_hex(32)
    with active_sessions_lock:
        now = monotonic()
        expired = [key for key, deadline in active_sessions.items() if deadline <= now]
        for key in expired:
            del active_sessions[key]
        active_sessions[auth_id] = now + app.permanent_session_lifetime.total_seconds()
    session["auth_id"] = auth_id
    session["user_id"] = user.id
    session["auth_signature"] = session_signature(user.password)
    session.permanent = remember


@app.before_request
def protect_request():
    try:
        loopback = ip_address(request.remote_addr).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        abort(403)

    if request.url_rule is None:
        return

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        expected = session.get("csrf_token")
        supplied = request.headers.get("X-CSRF-Token", "")
        if not (expected and supplied.isascii() and hmac.compare_digest(expected, supplied)):
            abort(403, description="Недействительный CSRF-токен")

    g.user = None
    # Logout can revoke the session ID even if its password signature has changed.
    if request.endpoint not in {"static", "logout"} and "user_id" in session:
        with active_sessions_lock:
            active = active_sessions.get(session.get("auth_id"), 0) > monotonic()
        user = db.session.get(User, session["user_id"]) if active else None
        if user and hmac.compare_digest(session.get("auth_signature", ""), session_signature(user.password)):
            g.user = user
        else:
            reset_session_cookie()


@app.context_processor
def script_nonce():
    g.script_nonce = token_hex(24)
    return {"script_nonce": g.script_nonce}


@app.after_request
def protect_response(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    nonce = f" 'nonce-{g.script_nonce}'" if "script_nonce" in g else ""
    response.headers["Content-Security-Policy"] = (
        f"default-src 'self'; script-src 'self'{nonce}; script-src-attr 'none'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'self'"
    )
    if request.endpoint != "static":
        response.headers["Cache-Control"] = "no-store"
    if response.mimetype == "text/html" and request.endpoint and request.method == "GET" and response.status_code == 200:
        session.setdefault("csrf_token", token_hex(32))
    token = session.get("csrf_token") if session.accessed else None
    if token and token != request.cookies.get("structo_csrf"):
        response.set_cookie(
            "structo_csrf", token, secure=app.config["SESSION_COOKIE_SECURE"],
            samesite=app.config["SESSION_COOKIE_SAMESITE"],
        )
    return response


@app.errorhandler(Exception)
def request_error(error):
    if isinstance(error, HTTPException):
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return error
        return jsonify(success=False, message=error.description, error=error.description), error.code
    app.logger.error("Request failed")
    return jsonify(success=False, message="Внутренняя ошибка сервера"), 500


def throttle_auth():
    # The app only accepts loopback connections, so each route has one shared budget.
    with auth_attempts_lock:
        now = monotonic()
        attempts = auth_attempts[request.endpoint]
        while attempts and attempts[0] <= now - AUTH_WINDOW_SECONDS:
            attempts.popleft()
        if len(attempts) >= AUTH_LIMIT:
            seconds = max(1, int(attempts[0] + AUTH_WINDOW_SECONDS - now) + 1)
            response = jsonify(success=False, message="Слишком много попыток. Попробуйте позже.")
            response.headers["Retry-After"] = str(seconds)
            response.status_code = 429
            return response
        attempts.append(now)


def require_user():
    if g.user is None:
        abort(401, description="Не авторизован")
    return g.user


def safe_path(root, *parts):
    candidate = root.joinpath(*parts)
    try:
        # Only exact paths are allowed, including every parent directory.
        if candidate.is_relative_to(root) and candidate.resolve() == candidate:
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    abort(404)


def user_artifact_directory(user):
    namespace = db.session.get(ArtifactNamespace, 1)
    if namespace is None or not re.fullmatch(r"[a-f0-9]{32}", namespace.token):
        abort(404)
    return safe_path(app.config["ARTIFACT_ROOT"], namespace.token, str(user.id))


def artifact_path(filename, *, converted=False):
    user = require_user()
    name = Path(filename)
    allowed = CONVERTED_EXTENSIONS if converted else {".obj"}
    if (
        not MODEL_STEM.fullmatch(name.stem)
        or (not converted and len(name.stem) > 120)
        or name.suffix.lower() not in allowed
        or name.name != filename
        or PureWindowsPath(filename).is_reserved()
        or "/" in filename or "\\" in filename
    ):
        abort(404)
    parts = ("converted", filename) if converted else (filename,)
    path = safe_path(user_artifact_directory(user), *parts)
    try:
        info = path.stat()
    except OSError:
        abort(404)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        abort(404)
    return path


@app.get("/static/<path:filename>")
def static(filename):
    if filename not in PUBLIC_ASSETS:
        abort(404)
    path = safe_path(STATIC_ROOT, *filename.split("/"))
    if not path.is_file():
        abort(404)
    return send_file(path)


@app.get("/")
def index():
    return render_template("index.html", lang=session.get("lang", "ru"))


@app.get("/prompt_guide")
def prompt_guide():
    return render_template("prompt_guide.html", lang=session.get("lang", "ru"))


@app.get("/about")
def about():
    return render_template("about.html", lang=session.get("lang", "ru"))


@app.get("/generate")
def main_page():
    return render_template("main_page.html", lang=session.get("lang", "ru"))


@app.get("/view_model")
def view_model():
    if g.user is None or not request.args.get("filename"):
        return redirect(url_for("main_page"))
    filename = request.args["filename"]
    artifact_path(filename)
    return render_template(
        "view_model.html",
        prompt=request.args.get("prompt", "Без описания"),
        filename=filename,
        model_url=url_for("serve_model", filename=filename),
        download_url=url_for("download_model", filename=filename),
    )


@app.get("/auth_status")
def auth_status():
    if g.user is None:
        return jsonify(authenticated=False)
    return jsonify(authenticated=True, username=g.user.username)


@app.post("/auth")
def auth():
    limited = throttle_auth()
    if limited is not None:
        return limited
    data = json_object()
    action = data.get("action")
    if action in ("register", "resend_code"):
        return jsonify(success=False, message="Регистрация по email отключена"), 503
    if action != "login":
        abort(400, description="Неизвестное действие")
    username = data.get("username")
    password = data.get("password")
    if not isinstance(username, str) or not 1 <= len(username) <= 150:
        abort(400, description="Укажите логин и пароль")
    if not isinstance(password, str) or not 1 <= len(password) <= 1024:
        abort(400, description="Укажите логин и пароль")

    user = User.query.filter_by(username=username).first()
    if not check_password_hash(user.password if user else DUMMY_PASSWORD_HASH, password) or user is None:
        app.logger.info("Login rejected")
        return jsonify(success=False, message="Неверный логин или пароль"), 401

    sign_in(user, data.get("remember_me") is True)
    app.logger.info("Login accepted")
    return jsonify(success=True)


@app.post("/logout")
def logout():
    clear_session()
    return jsonify(success=True)


@app.get("/set_language")
def get_language():
    return jsonify(lang=session.get("lang", "ru"))


@app.post("/set_language")
def set_language():
    lang = json_object().get("lang")
    if lang not in ("ru", "en"):
        abort(400, description="Укажите поддерживаемый язык")
    if lang != session.get("lang", "ru"):
        session["lang"] = lang
    return jsonify(success=True, lang=lang)


@app.get("/check_generator_status")
@app.get("/generation_progress")
@app.post("/generate_model")
def generator_unavailable():
    return jsonify(status="error", success=False, gpu_available=False,
                   message="Веб-генерация пока отключена. Shap-E запускается отдельно."), 503


@app.get("/models/<filename>")
def serve_model(filename):
    return send_file(artifact_path(filename), mimetype="model/obj")


@app.get("/download_model/<filename>")
def download_model(filename):
    return send_file(artifact_path(filename), as_attachment=True)


@app.get("/check_confirmation")
def check_confirmation():
    if g.user is None:
        return jsonify(confirmed=False)
    return jsonify(confirmed=bool(g.user.confirmed), username=g.user.username)


@app.post("/verify_code", endpoint="verify_code")
@app.post("/reset_password", endpoint="reset_password")
def email_action_unavailable():
    limited = throttle_auth()
    if limited is not None:
        return limited
    return jsonify(success=False, message="Подтверждение и восстановление по email отключены"), 503


@app.get("/account")
def account():
    if g.user is None:
        return redirect(url_for("main_page"))
    return render_template("account.html", lang=session.get("lang", "ru"))


@app.get("/user_profile")
def user_profile():
    user = require_user()
    return jsonify(success=True, username=user.username, email=user.email,
                   display_name=user.display_name, confirmed=bool(user.confirmed))


@app.get("/user_models")
def user_models():
    user = require_user()
    records = DownloadedFile.query.filter_by(user_id=user.id).order_by(DownloadedFile.download_time.desc()).all()
    models = []
    for record in records:
        try:
            artifact_path(record.filename, converted=True)
        except HTTPException as error:
            if error.code == 404:
                continue
            raise
        models.append({
            "id": record.id, "filename": record.filename, "prompt": record.prompt,
            "created_at": record.download_time.isoformat(), "converted": True,
        })
    directory = user_artifact_directory(user)
    for file in sorted(directory.glob("*.obj")):
        try:
            artifact_path(file.name)
        except HTTPException as error:
            if error.code == 404:
                continue
            raise
        models.append({"filename": file.name, "prompt": file.stem, "converted": False})
    return jsonify(success=True, models=models)


@app.post("/change_password")
def change_password():
    user = require_user()
    limited = throttle_auth()
    if limited is not None:
        return limited
    data = json_object()
    current_password = data.get("current_password")
    new_password = data.get("new_password")
    if not isinstance(current_password, str) or not 1 <= len(current_password) <= 1024:
        abort(400, description="Укажите текущий пароль")
    if not isinstance(new_password, str) or not 8 <= len(new_password) <= 1024:
        abort(400, description="Новый пароль должен содержать не менее 8 символов")
    if not check_password_hash(user.password, current_password):
        app.logger.info("Password change rejected")
        return jsonify(success=False, message="Неверный текущий пароль"), 401
    new_hash = generate_password_hash(new_password, method="pbkdf2:sha256")
    with active_sessions_lock:
        if active_sessions.get(session.get("auth_id"), 0) <= monotonic():
            abort(401, description="Требуется вход")
        updated = User.query.filter_by(id=user.id, password=user.password).update({"password": new_hash})
        if not updated:
            db.session.rollback()
            abort(409, description="Пароль уже изменён")
        db.session.commit()
        # Keep the original ID so logout can also revoke the updated cookie.
        session["auth_signature"] = session_signature(new_hash)
        session["csrf_token"] = token_hex(32)
    app.logger.info("Password changed")
    return jsonify(success=True, message="Пароль успешно изменён")


@app.post("/update_profile")
def update_profile():
    user = require_user()
    name = json_object().get("display_name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 150:
        abort(400, description="Укажите отображаемое имя")
    user.display_name = name.strip()
    db.session.commit()
    return jsonify(success=True, message="Профиль успешно обновлён", username=user.username,
                   email=user.email, display_name=user.display_name)


@app.get("/subscriptions")
def subscriptions():
    if g.user is None:
        return redirect(url_for("main_page"))
    return render_template("subscriptions.html", subscription=g.user.subscription)


@app.get("/pay")
def pay():
    return render_template("pay.html", plan=request.args.get("plan", ""))


@app.get("/api/subscription")
@app.get("/check_subscription")
def api_subscription():
    return jsonify(subscription=g.user.subscription if g.user else 1)


@app.post("/translate")
def translate_text():
    value = json_object().get("text")
    if not isinstance(value, str):
        abort(400, description="Укажите текст")
    if re.search(r"[А-Яа-яЁё]", value):
        return jsonify(error="Локальный перевод отключён. Введите промпт на английском"), 503
    return jsonify(translated_text=value)


@app.get("/api/formats")
def get_supported_formats():
    return jsonify(formats=ModelConverter.get_supported_formats())


@app.post("/api/convert/<filename>")
def convert_model(filename):
    source = artifact_path(filename)
    data = json_object()
    target_format = data.get("format")
    if not isinstance(target_format, str) or target_format not in ModelConverter.SUPPORTED_FORMATS:
        abort(400, description="Неподдерживаемый формат")
    prompt = data.get("prompt", "Без описания")
    if not isinstance(prompt, str) or len(prompt) > 500:
        abort(400, description="Некорректное описание модели")
    safe_path(source.parent, "converted")
    result = ModelConverter(source.parent).convert_model(source.name, target_format)
    if not result["success"]:
        abort(400, description="Не удалось конвертировать модель")
    db.session.add(DownloadedFile(user_id=g.user.id, filename=result["filename"], prompt=prompt))
    db.session.commit()
    return jsonify(success=True, filename=result["filename"],
                   url=url_for("download_converted_file", filename=result["filename"]))


@app.get("/download_converted/<filename>")
def download_converted_file(filename):
    return send_file(artifact_path(filename, converted=True), as_attachment=True)


class LocalRequestHandler(WSGIRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        try:
            # Werkzeug parses the target while building the WSGI environment.
            urlsplit(self.path)
        except ValueError:
            self.send_error(400)
            return False
        return True

    def send_error(self, code, message=None, explain=None):
        # Parser-supplied messages can contain arbitrary request text.
        super().send_error(code)

    def log_request(self, code="-", size="-"):
        self.log("info", "HTTP response %s, size %s", code, size)


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.logger.setLevel(logging.INFO)
    with app.app_context():
        init_local_db()
    app.run(host="127.0.0.1", port=5003, debug=False, request_handler=LocalRequestHandler)
