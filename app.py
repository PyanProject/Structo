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
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid5

import click
from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_file, session, url_for
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.serving import WSGIRequestHandler

import generation_queue as queue
from crm import crm
from generation_artifacts import ARTIFACT_TOO_LARGE, MAX_OBJ_BYTES, WORKER_FAILURE_CODE_HEADER, validate_obj
from translator import TranslationUnavailable, translate_prompt
from model_converter import ModelConverter
from structo_db import ArtifactNamespace, AuditEvent, DownloadedFile, GenerationJob, User, db, postgres_url
from support import support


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
    SQLALCHEMY_DATABASE_URI=postgres_url(),
    ARTIFACT_ROOT=Path(app.instance_path) / "artifacts",
    WORKER_TOKEN=os.environ.get("STRUCTO_WORKER_TOKEN", ""),
)
if app.config["WORKER_TOKEN"] and not re.fullmatch(r"[a-f0-9]{64}", app.config["WORKER_TOKEN"]):
    raise RuntimeError("STRUCTO_WORKER_TOKEN must be 64 lowercase hexadecimal characters.")

db.init_app(app)
app.register_blueprint(crm)
app.register_blueprint(support)
AUTH_LIMIT = 5
AUTH_WINDOW_SECONDS = 60
auth_attempts = defaultdict(deque)
auth_attempts_lock = Lock()
active_sessions = {}
active_sessions_lock = Lock()
DUMMY_PASSWORD_HASH = generate_password_hash(token_hex(32), method="pbkdf2:sha256")
MODEL_STEM = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,139}")
GENERATION_REQUEST_NAMESPACE = UUID("43c85387-9d8a-48dd-894d-afccf16109dc")
JOB_ARTIFACT = re.compile(
    r"job-([a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\.obj",
    re.IGNORECASE | re.ASCII,
)
PROTECTED_PAGES = {"account", "view_model", "subscriptions"}
WORKER_ENDPOINTS = {"worker_claim", "worker_heartbeat", "worker_fail", "worker_complete"}
CONVERTED_EXTENSIONS = {item["extension"] for item in ModelConverter.SUPPORTED_FORMATS.values()}
PUBLIC_ASSETS = {
    "account.js", "scripts.js", "styles.css", "subscriptions.js", "subscriptions.css", "css/crm.css",
    "css/generator.css", "css/prompt_guide.css", "js/CustomOBJLoader.js", "js/GeneratedOBJLoader.js",
    "js/prompt_guide.js", "js/structo.js", "js/model-download.js", "js/model-viewer.js", "js/crm-refresh.js",
    "js/crm-layout.js",
    "pictures/mfavicon.ico", "vendor/three.min.js", "vendor/OrbitControls.js", "vendor/OBJLoader.js",
    "pictures/model-preview.svg", "pictures/demo-preview.svg",
}


@app.cli.command("bootstrap-admin")
@click.option("--username", prompt=True)
@click.option("--email", prompt=True)
def bootstrap_admin(username, email):
    """Create a synthetic administrator for the local demo."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,149}", username):
        raise click.ClickException("Enter a demo username using letters, digits, dots, underscores or hyphens.")
    if len(email) > 150 or not re.fullmatch(r"[a-zA-Z0-9._+-]+@example\.invalid", email):
        raise click.ClickException("Enter a synthetic email at example.invalid.")
    password = click.prompt("Password", hide_input=True, confirmation_prompt=True)
    if not 12 <= len(password) <= 1024:
        raise click.ClickException("Use a password of 12 to 1024 characters.")

    statement = (
        insert(User)
        .values(username=username, email=email, confirmed=1, role="admin",
                password=generate_password_hash(password, method="pbkdf2:sha256"))
        .on_conflict_do_nothing()
        .returning(User.id)
    )
    try:
        with db.session.begin():
            user_id = db.session.execute(statement).scalar_one_or_none()
            if user_id is None:
                raise click.ClickException("The username or email already exists.")
            db.session.add(AuditEvent(user_id=user_id, action="admin_bootstrapped"))
    except SQLAlchemyError:
        raise click.ClickException("Database write failed. Check connectivity and apply Alembic migrations.") from None
    click.echo("Administrator created.")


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

    if request.endpoint in WORKER_ENDPOINTS:
        token = app.config["WORKER_TOKEN"]
        supplied = request.headers.get("Authorization", "")
        if not token:
            abort(503, description="Generation worker is disabled.")
        if not supplied.isascii() or not hmac.compare_digest(supplied, f"Bearer {token}"):
            abort(401, description="Worker authentication required.")
        return

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        expected = session.get("csrf_token")
        supplied = request.headers.get("X-CSRF-Token")
        if supplied is None and request.blueprint in {crm.name, support.name}:
            supplied = request.form.get("csrf_token")
        if not (expected and supplied and supplied.isascii() and hmac.compare_digest(expected, supplied)):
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

    if g.user is None and request.method in {"GET", "HEAD"} and is_protected_page(request.endpoint):
        return redirect(url_for("login", next=request.full_path.removesuffix("?")))

    if request.blueprint == crm.name:
        require_admin()
    elif request.blueprint == support.name:
        require_user()


@app.context_processor
def script_nonce():
    g.script_nonce = token_hex(24)
    return {"script_nonce": g.script_nonce, "current_year": datetime.now().year}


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


def require_admin():
    user = require_user()
    if user.role != "admin":
        abort(403)
    return user


def is_protected_page(endpoint):
    return endpoint in PROTECTED_PAGES or endpoint.startswith((f"{crm.name}.", f"{support.name}."))


def login_return_to(value):
    if (
        not isinstance(value, str) or not value.startswith("/") or value.startswith("//")
        or "\\" in value or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        return None
    try:
        target = urlsplit(value)
        if target.scheme or target.netloc or target.fragment or "%" in target.path:
            return None
        endpoint, _ = app.url_map.bind("").match(target.path, method="GET")
    except (HTTPException, ValueError):
        return None
    return value if is_protected_page(endpoint) else None


def safe_path(root, *parts):
    candidate = root.joinpath(*parts)
    try:
        # Only exact paths are allowed, including every parent directory.
        if candidate.is_relative_to(root) and candidate.resolve() == candidate:
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    abort(404)


def owner_artifact_directory(owner_id):
    namespace = db.session.get(ArtifactNamespace, 1)
    if namespace is None or not re.fullmatch(r"[a-f0-9]{32}", namespace.token):
        abort(404)
    return safe_path(app.config["ARTIFACT_ROOT"], namespace.token, str(owner_id))


def user_artifact_directory(user):
    return owner_artifact_directory(user.id)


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
    if not converted and (artifact := JOB_ARTIFACT.fullmatch(filename)):
        job = db.session.get(GenerationJob, UUID(hex=artifact[1]))
        if job is None or job.owner_id != user.id or job.state != "succeeded" or queue.filename(job.id) != filename:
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


def artifact_prompt(filename, fallback):
    generated = JOB_ARTIFACT.fullmatch(filename)
    if generated:
        return db.session.get(GenerationJob, UUID(hex=generated[1])).prompt
    return fallback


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
    if not request.args.get("filename"):
        return redirect(url_for("main_page"))
    filename = request.args["filename"]
    artifact_path(filename)
    return render_template(
        "view_model.html",
        lang=session.get("lang", "ru"),
        prompt=artifact_prompt(filename, request.args.get("prompt", "Без описания")),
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
    if not isinstance(username, str) or not 1 <= len(username) <= 150 or "\x00" in username:
        abort(400, description="Укажите логин и пароль")
    if not isinstance(password, str) or not 1 <= len(password) <= 1024:
        abort(400, description="Укажите логин и пароль")

    user = User.query.filter_by(username=username).first()
    if not check_password_hash(user.password if user else DUMMY_PASSWORD_HASH, password) or user is None:
        app.logger.info("Login rejected")
        return jsonify(success=False, message="Неверный логин или пароль"), 401

    sign_in(user, data.get("remember_me") is True)
    app.logger.info("Login accepted")
    if "next" in data:
        return jsonify(success=True, next=login_return_to(data["next"]) or url_for("main_page"))
    return jsonify(success=True)


@app.get("/login")
def login():
    next_page = login_return_to(request.args.get("next")) or url_for("main_page")
    if g.user is not None:
        return redirect(next_page)
    return render_template("login.html", next_page=next_page, lang=session.get("lang", "ru"))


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
def generator_status():
    status, heartbeat = queue.worker_status()
    return jsonify(status=status, heartbeat=heartbeat)


@app.post("/generate_model")
def submit_generation():
    user = require_user()
    prompt = json_object().get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 500 or not prompt.strip().isprintable():
        abort(400, description="Enter a printable prompt of 1 to 500 characters.")
    prompt = prompt.strip()
    key = request.headers.get("Idempotency-Key")
    if key is not None and not re.fullmatch(r"[A-Za-z0-9._~-]{1,128}", key):
        abort(400, description="Некорректный ключ запроса.")
    job_id = uuid5(GENERATION_REQUEST_NAMESPACE, f"{user.id}:{key}") if key is not None else None
    queue.lock_owner(user.id)
    queue.expire_leases(GenerationJob.owner_id == user.id)
    existing = db.session.get(GenerationJob, job_id) if job_id is not None else None
    if existing is not None:
        if existing.owner_id != user.id or existing.prompt != prompt:
            return jsonify(success=False, code="idempotency_key_conflict",
                           message="Этот ключ уже использован для другого запроса."), 409
        return generation_submission(existing)
    active = queue.active_job(user.id)
    if active is not None:
        state = generation_state(active)
        db.session.commit()
        return jsonify(success=False, code=queue.ACTIVE_JOB_EXISTS, message=queue.ACTIVE_JOB_MESSAGE, job=state), 409
    translated = local_generation_prompt(prompt)
    job = GenerationJob(owner_id=user.id, prompt=prompt,
                        translated_prompt=translated if translated != prompt else None)
    if job_id is not None:
        job.id = job_id
    db.session.add(job)
    db.session.flush()
    return generation_submission(job)


def generation_submission(job):
    status_url = url_for("generation_progress", job_id=job.id)
    response = jsonify(success=True, job_id=job.id, status=job.state, status_url=status_url,
                       created_at=job.created_at.isoformat())
    db.session.commit()
    return response, 202, {"Location": status_url}


@app.get("/generation_progress")
def generation_progress_missing_id():
    require_user()
    abort(400, description="A generation job ID is required.")


@app.get("/generation_progress/<uuid:job_id>")
def generation_progress(job_id):
    user = require_user()
    scope = (GenerationJob.id == job_id, GenerationJob.owner_id == user.id)
    expired = queue.expire_leases(*scope)
    job = db.session.execute(db.select(GenerationJob).where(*scope)).scalar_one_or_none()
    if job is None:
        abort(404)
    result = generation_state(job)
    if expired:
        db.session.commit()
    return jsonify(result)


@app.get("/generation_current")
def generation_current():
    user = require_user()
    expired = queue.expire_leases(GenerationJob.owner_id == user.id)
    current = queue.current_job(user.id)
    result = generation_state(current) if current is not None else None
    if expired:
        db.session.commit()
    return jsonify(active=result is not None and result["status"] in queue.ACTIVE_STATES, job=result)


def generation_state(job):
    result = dict(job_id=job.id, status=job.state, attempts=job.attempts, prompt=job.prompt,
                  created_at=job.created_at.isoformat())
    if job.state == "succeeded":
        filename = queue.filename(job.id)
        result.update(
            filename=filename, model_url=url_for("serve_model", filename=filename),
            download_url=url_for("download_model", filename=filename),
        )
    elif job.state == "failed" and job.last_error == ARTIFACT_TOO_LARGE:
        result["error_code"] = ARTIFACT_TOO_LARGE
    return result


@app.post("/worker/claim")
def worker_claim():
    job = queue.claim()
    queue.record_worker_contact(queue.database_time())
    if job is None:
        db.session.commit()
        return "", 204
    response = jsonify(job_id=job.id, prompt=job.translated_prompt or job.prompt, lease_token=job.lease_token,
                       attempt=job.attempts, lease_seconds=int(queue.LEASE.total_seconds()))
    db.session.commit()
    return response


def worker_attempt(job_id):
    try:
        token = UUID(request.headers.get("X-Structo-Lease", ""))
    except ValueError:
        abort(409, description="Invalid or expired job lease.")
    return queue.lock_attempt(job_id, token)


def require_live_attempt(job, now):
    if not queue.live(job, now):
        abort(409, description="Invalid or expired job lease.")


@app.post("/worker/jobs/<uuid:job_id>/heartbeat")
def worker_heartbeat(job_id):
    job = worker_attempt(job_id)
    now = queue.database_time()
    require_live_attempt(job, now)
    job.lease_expires_at = queue.as_utc(now) + queue.LEASE
    queue.record_worker_contact(now)
    db.session.commit()
    return "", 204


@app.post("/worker/jobs/<uuid:job_id>/fail")
def worker_fail(job_id):
    job = worker_attempt(job_id)
    now = queue.database_time()
    require_live_attempt(job, now)
    reason = request.headers.get(WORKER_FAILURE_CODE_HEADER)
    if reason is not None and reason != ARTIFACT_TOO_LARGE:
        abort(400, description="Unsupported worker failure code.")
    queue.retry_or_fail(job, now, reason or queue.WORKER_FAILED)
    queue.record_worker_contact(now)
    db.session.commit()
    return "", 204


def acknowledge_completed(job, path):
    if job is None or job.state != "succeeded":
        return False
    try:
        info = path.stat()
    except FileNotFoundError:
        abort(409, description="The published OBJ is missing.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        abort(409, description="The published OBJ is unavailable.")
    queue.record_worker_contact(queue.database_time())
    db.session.commit()
    return True


@app.post("/worker/jobs/<uuid:job_id>/complete")
def worker_complete(job_id):
    if request.content_length is not None and request.content_length > MAX_OBJ_BYTES:
        abort(413, description="OBJ size exceeds 64 MiB.")
    # Allow one sentinel byte so an exactly full streamed body can reach EOF.
    request.max_content_length = MAX_OBJ_BYTES + 1
    job = worker_attempt(job_id)
    if job is None:
        abort(409, description="Invalid or expired job lease.")
    directory = owner_artifact_directory(job.owner_id)
    path = safe_path(directory, queue.filename(job.id))
    # Keep the winning token and validate the delivery before crediting a replay.
    if job.state != "succeeded":
        require_live_attempt(job, queue.database_time())
    if request.mimetype != "model/obj":
        abort(400, description="An OBJ result is required.")
    # Receiving and validating can take seconds. Let heartbeats renew the lease.
    db.session.rollback()
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        try:
            size = 0
            while chunk := request.stream.read(64 * 1024):
                size += len(chunk)
                if size > MAX_OBJ_BYTES:
                    abort(413, description="OBJ size exceeds 64 MiB.")
                stream.write(chunk)
            stream.flush()
            stream.seek(0)
            try:
                validate_obj(stream)
            except ValueError:
                abort(400, description="The result is not a valid Shap-E OBJ.")
            os.fsync(stream.fileno())
            stream.close()
            job = worker_attempt(job_id)
            if acknowledge_completed(job, path):
                return "", 204
            now = queue.database_time()
            require_live_attempt(job, now)
            lease_expires_at = job.lease_expires_at
            job.state = "succeeded"
            job.lease_expires_at = None
            job.finished_at = now
            queue.record_worker_contact(now)
            db.session.flush()
            if queue.as_utc(queue.database_time()) >= queue.as_utc(lease_expires_at):
                abort(409, description="Invalid or expired job lease.")
            # A failed or interrupted commit leaves an owner-invisible orphan.
            # A later live attempt may replace it under the same row lock.
            staged.replace(path)
            db.session.commit()
        finally:
            stream.close()
            staged.unlink(missing_ok=True)
    return "", 204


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
    return render_template("account.html", lang=session.get("lang", "ru"))


@app.get("/user_profile")
def user_profile():
    user = require_user()
    return jsonify(success=True, username=user.username, email=user.email,
                   display_name=user.display_name, confirmed=bool(user.confirmed))


@app.get("/user_models")
def user_models():
    user = require_user()
    directory = user_artifact_directory(user)
    jobs = GenerationJob.query.filter_by(owner_id=user.id, state="succeeded").all()
    models = [
        history_model(queue.filename(job.id), job.prompt, job.finished_at or job.created_at, job.id)
        for job in jobs
    ]
    for file in directory.glob("*"):
        if file.suffix.lower() != ".obj" or JOB_ARTIFACT.fullmatch(file.name):
            continue
        path = available_artifact(file.name)
        if path:
            models.append(history_model(
                file.name, file.stem, datetime.fromtimestamp(path.stat().st_mtime, timezone.utc),
            ))

    sources = defaultdict(list)
    for model in models:
        for fmt, info in ModelConverter.SUPPORTED_FORMATS.items():
            filename = f"{Path(model['filename']).stem}_{fmt}{info['extension']}"
            sources[filename].append(model)

    # Keep one entry per file. Older records lack an explicit source and may repeat.
    records = DownloadedFile.query.filter_by(user_id=user.id).order_by(
        DownloadedFile.download_time.desc().nulls_last(), DownloadedFile.id.desc(),
    )
    latest = {}
    for record in records:
        latest.setdefault(record.filename, record)

    try:
        converted_root = safe_path(directory, "converted")
    except HTTPException as error:
        if error.code != 404:
            raise
        return jsonify(success=True, models=sort_history(models))

    for file in converted_root.glob("*"):
        path = available_artifact(file.name, converted=True)
        if not path:
            continue
        download_url = url_for("download_converted_file", filename=file.name)
        parents = sources[file.name]
        if len(parents) == 1:
            parents[0]["formats"].append({"extension": file.suffix.lower(), "download_url": download_url})
            continue
        record = latest.get(file.name)
        created_at = record.download_time if record else None
        models.append({
            "id": f"converted:{file.name}", "filename": file.name,
            "prompt": (record.prompt if record else None) or file.stem,
            "created_at": (created_at or datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)).isoformat(),
            "converted": True, "download_url": download_url,
            "formats": [],
        })
    return jsonify(success=True, models=sort_history(models))


def available_artifact(filename, *, converted=False):
    try:
        return artifact_path(filename, converted=converted)
    except HTTPException as error:
        if error.code != 404:
            raise
        return None


def history_model(filename, prompt, created_at, job_id=None):
    available = available_artifact(filename)
    return {
        "id": str(job_id) if job_id else f"obj:{filename}", "filename": filename, "prompt": prompt,
        "created_at": created_at.isoformat(), "converted": False, "formats": [],
        "model_url": url_for("serve_model", filename=filename) if available else None,
        "view_url": url_for("view_model", filename=filename) if available else None,
        "download_url": url_for("download_model", filename=filename) if available else None,
    }


def sort_history(models):
    for model in models:
        model["formats"].sort(key=lambda entry: (entry["extension"], entry["download_url"]))
    return sorted(models, key=lambda model: (model["created_at"], model["id"]), reverse=True)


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
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 150 or "\x00" in name:
        abort(400, description="Укажите отображаемое имя")
    user.display_name = name.strip()
    db.session.commit()
    return jsonify(success=True, message="Профиль успешно обновлён", username=user.username,
                   email=user.email, display_name=user.display_name)


@app.get("/subscriptions")
def subscriptions():
    return render_template("subscriptions.html", subscription=g.user.subscription)


@app.get("/pay")
def pay():
    return render_template("pay.html", plan=request.args.get("plan", ""))


@app.get("/api/subscription")
@app.get("/check_subscription")
def api_subscription():
    return jsonify(subscription=g.user.subscription if g.user else 1)


def local_generation_prompt(value):
    try:
        return translate_prompt(value, os.environ.get("STRUCTO_TRANSLATION_MODEL"))
    except TranslationUnavailable:
        description = (
            "Local translation is unavailable. Enter the prompt in English."
            if session.get("lang") == "en" else
            "Локальный перевод недоступен. Введите промпт на английском."
        )
        abort(503, description=description)


@app.post("/translate")
def translate_text():
    value = json_object().get("text")
    if not isinstance(value, str) or not 1 <= len(value) <= 500 or not value.isprintable():
        abort(400, description="Enter printable text of 1 to 500 characters.")
    return jsonify(translated_text=local_generation_prompt(value))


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
    if not isinstance(prompt, str) or len(prompt) > 500 or "\x00" in prompt:
        abort(400, description="Некорректное описание модели")
    prompt = artifact_prompt(filename, prompt)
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
    app.run(host="127.0.0.1", port=5003, debug=False, request_handler=LocalRequestHandler)
