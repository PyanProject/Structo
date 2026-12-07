from flask import Flask, request, render_template, send_from_directory, redirect, url_for, jsonify, session
import os
import re
from pathlib import Path
from secrets import token_hex
from datetime import datetime, timedelta
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from random import randint
from model_converter import ModelConverter

# =============================================================================
# Инициализация приложения и конфигурация
# =============================================================================

# Создаем приложение с относительной конфигурацией
app = Flask(__name__, instance_relative_config=True)
MODELS_FOLDER = Path(app.static_folder) / "models"
app.config["SECRET_KEY"] = os.environ.get("STRUCTO_SECRET_KEY") or token_hex(32)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Local development uses a separate database. The historical SQLite is a backup.
local_db = os.environ.get("STRUCTO_LOCAL_DB")
if local_db:
    db_file = Path(local_db).resolve()
    backup = Path(app.instance_path) / "users.db"
    if db_file == backup.resolve() or (db_file.exists() and backup.exists() and db_file.samefile(backup)):
        raise RuntimeError("Выберите отдельный SQLite-файл для разработки")
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_file.as_posix()}"
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite://"

SMTP_HOST = os.environ.get("STRUCTO_SMTP_HOST")
SMTP_USER = os.environ.get("STRUCTO_SMTP_USER")
SMTP_PASSWORD = os.environ.get("STRUCTO_SMTP_PASSWORD")
SMTP_ENABLED = bool(SMTP_HOST and SMTP_USER and SMTP_PASSWORD)

db = SQLAlchemy(app)

class User(db.Model):
    """Модель пользователя."""
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    confirmed = db.Column(db.Integer, default=0)
    confirmation_code = db.Column(db.Integer, default=0)
    display_name = db.Column(db.String(150))
    subscription = db.Column(db.Integer, default=1)

class DownloadedFile(db.Model):
    """Модель загруженного файла."""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(150), nullable=False)
    prompt = db.Column(db.String(500))  # Добавляем сохранение промпта
    download_time = db.Column(db.DateTime, default=datetime.utcnow)

@app.route('/')
def index():
    lang = session.get('lang', 'ru')  
    return render_template('index.html', lang=lang)

@app.route('/prompt_guide')
def prompt_guide():
    lang = session.get('lang', 'ru')
    return render_template('prompt_guide.html', lang=lang)

@app.route('/about')
def about():
    lang = session.get('lang', 'ru')
    return render_template('about.html', lang=lang)

@app.route('/generate')
def main_page():
    lang = session.get('lang', 'ru')
    return render_template('main_page.html', lang=lang)

@app.route('/view_model')
def view_model():
    """Страница для просмотра сгенерированной модели"""
    prompt = request.args.get('prompt', 'Без описания')
    filename = request.args.get('filename', '')
    model_url = url_for('serve_model', filename=filename) if filename and filename == Path(filename).name else ''
    download_url = url_for('download_model', filename=filename) if model_url else ''
    
    # Если нет URL модели, перенаправляем на главную
    if not model_url:
        return redirect(url_for('main_page'))
    
    # Форматируем время создания (текущее время для простоты)
    created_at = datetime.now().strftime("%d.%m.%Y, %H:%M")
    
    return render_template(
        'view_model.html',
        prompt=prompt,
        filename=filename,
        model_url=model_url,
        download_url=download_url,
        created_at=created_at
    )

# =============================================================================
# Маршруты для аутентификации
# =============================================================================

@app.route('/auth_status', methods=['GET'])
def auth_status():
    """Проверка статуса авторизации"""
    try:
        if 'user_id' not in session:
            return jsonify({'authenticated': False}), 200
            
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({'authenticated': False}), 200
            
        return jsonify({
            'authenticated': True,
            'username': user.username
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке авторизации: {str(e)}")
        return jsonify({
            'authenticated': False,
            'error': str(e)
        }), 500

@app.route('/auth', methods=['POST'])
def auth():
    print("[DEBUG] Получен запрос на /auth")
    print("[DEBUG] Content-Type:", request.headers.get('Content-Type'))
    
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(success=False, message='Ожидается JSON-объект'), 400
        action = data.get('action')
        print(f"[DEBUG] Action: {action}")

        if action == 'login':
            username = data.get('username')
            password = data.get('password')
            remember_me = data.get('remember_me', False)
            user = User.query.filter_by(username=username).first()
            if user and isinstance(password, str) and check_password_hash(user.password, password):
                session['user_id'] = user.id
                session.permanent = remember_me
                return jsonify({'success': True})
            return jsonify({'success': False, 'message': 'Неверный логин или пароль'}), 401

        elif action == 'register':
            if not SMTP_ENABLED:
                return jsonify(success=False, message='Регистрация по email отключена'), 503
            username = data.get('username')
            password = data.get('password')
            email = data.get('email')
            confirmation_code = randint(100000, 999999)
            print(f"[DEBUG] Регистрация пользователя: {username}, {email}")
            
            if User.query.filter_by(username=username).first():
                response = jsonify({'success': False, 'message': 'Пользователь с таким логином уже существует'})
                print("[DEBUG] Ответ:", response.get_data(as_text=True))
                return response, 400

            password_hash = generate_password_hash(password, method='pbkdf2:sha256', salt_length=16)
            new_user = User(username=username, password=password_hash, email=email, confirmation_code=confirmation_code)
            db.session.add(new_user)
            db.session.commit()


            try:
                msg = MIMEMultipart()
                msg['From'] = SMTP_USER
                msg['To'] = email
                msg['Subject'] = "Добро пожаловать!"

                body = f"""
                Здравствуйте, {username}!
                Спасибо за регистрацию на проекте Structo.
                
                Для завершения регистрации введите код подтверждения на сайте: {confirmation_code}

                Если Вы не регистрировались на нашем сайте, проигнорируйте это письмо.
                
                С уважением,
                Команда поддержки Pyan Inc.
                """
                msg.attach(MIMEText(body, 'plain', 'utf-8'))  

                with smtplib.SMTP_SSL(SMTP_HOST, 465, timeout=10, context=ssl.create_default_context()) as server:
                    server.login(SMTP_USER, SMTP_PASSWORD)
                    server.send_message(msg)
                
                print(f"[DEBUG] Письмо успешно отправлено на {email}")

            except Exception as e:
                print(f"[ERROR] Ошибка при отправке письма: {str(e)}")
                return jsonify({'success': False, 'message': str(e)}), 500
            
            response = jsonify({'success': True})
            print("[DEBUG] Ответ:", response.get_data(as_text=True))
            return response
        
        elif action == 'resend_code':
            if not SMTP_ENABLED:
                return jsonify(success=False, message='Отправка email отключена'), 503
            email = data.get('email')
            confirmation_code = randint(100000, 999999)
            print(f"[DEBUG] Отправка кода подтверждения на {email}")
            

            user = User.query.filter_by(email=email).first()
            if user is None:
                return jsonify(success=False, message='Пользователь не найден'), 404

            user.confirmation_code = confirmation_code
            db.session.commit()

            try:
                msg = MIMEMultipart()
                msg['From'] = SMTP_USER
                msg['To'] = email
                msg['Subject'] = "Повторный код подтверждения"

                body = f"""
                Высылаем Вам новый код подтверждения для регистрации на сайте: {confirmation_code}

                Если Вы не регистрировались на нашем сайте, проигнорируйте это письмо.
                
                С уважением,
                Команда поддержки Pyan Inc.
                """
                msg.attach(MIMEText(body, 'plain', 'utf-8'))  

                with smtplib.SMTP_SSL(SMTP_HOST, 465, timeout=10, context=ssl.create_default_context()) as server:
                    server.login(SMTP_USER, SMTP_PASSWORD)
                    server.send_message(msg)
                
                print(f"[DEBUG] Письмо успешно отправлено на {email}")

            except Exception as e:
                print(f"[ERROR] Ошибка при отправке письма: {str(e)}")
                return jsonify({'success': False, 'message': str(e)}), 500
            
            response = jsonify({'success': True})
            print("[DEBUG] Ответ:", response.get_data(as_text=True))
            return response
            
        return jsonify(success=False, message='Неизвестное действие'), 400

    except Exception as e:
        print(f"[ERROR] Ошибка при обработке запроса: {str(e)}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/logout', methods=['GET'])
def logout():
    session.pop('user_id', None)
    return jsonify({'success': True})

@app.route('/set_language', methods=['POST', 'GET'])
def set_language():
    try:
        if request.method == 'POST':
            
            data = request.get_json()
                
            lang = data.get('lang')
                
            session['lang'] = lang
            return jsonify({'success': True, 'lang': lang})
        else:
            lang = session.get('lang', 'ru')
            return jsonify({'lang': lang})
    except Exception as e:
        return jsonify({'error': f'Внутренняя ошибка сервера: {str(e)}'}), 500

def get_translation(key):
    translations = {
        'en': {
            'welcome': 'Welcome to your profile!',
            'logout_success': 'You have successfully logged out.',
        },
        'ru': {
            'welcome': 'Добро пожаловать в личный кабинет!',
            'logout_success': 'Вы успешно вышли из системы.',
        },
    }
    lang = session.get('lang', 'ru')
    return translations[lang].get(key, key)

# =============================================================================
# Маршруты для работы с генератором моделей
# =============================================================================

@app.route('/check_generator_status')
@app.route('/proxy/health')
@app.route('/generation_progress')
@app.route('/proxy/progress')
@app.route('/generate_model', methods=['POST'])
@app.route('/proxy/generate', methods=['POST'])
@app.route('/proxy/download/<path:filename>')
def generator_unavailable(filename=None):
    return jsonify(status="error", success=False, gpu_available=False,
                   message="Веб-генерация пока отключена. Shap-E запускается отдельно."), 503


@app.route('/models/<filename>')
def serve_model(filename):
    return send_from_directory(MODELS_FOLDER, filename, mimetype="model/obj")


@app.route('/download_model/<filename>')
def download_model(filename):
    response = send_from_directory(MODELS_FOLDER, filename, as_attachment=True)
    if request.method == "GET" and "user_id" in session:
        user_id = session["user_id"]
        existing = DownloadedFile.query.filter_by(user_id=user_id, filename=filename).first()
        if existing is None:
            db.session.add(DownloadedFile(
                user_id=user_id, filename=filename, prompt=request.args.get("prompt", "")[:500],
            ))
            db.session.commit()
    return response


@app.route('/check_confirmation', methods=['GET'])
def check_confirmation():
    """Проверка подтверждения аккаунта"""
    try:
        if 'user_id' not in session:
            return jsonify({'confirmed': False}), 200
            
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({'confirmed': False}), 200
            
        return jsonify({
            'confirmed': bool(user.confirmed),
            'username': user.username
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке подтверждения: {str(e)}")
        return jsonify({
            'confirmed': False,
            'error': str(e)
        }), 500

@app.route('/verify_code', methods=['POST'])
def verify_code():
    """Проверка кода подтверждения, отправленного по email"""
    try:
        data = request.get_json()
        username = data.get('username')
        code = data.get('code')
        
        if not username or not code:
            return jsonify({
                'success': False,
                'message': 'Не указано имя пользователя или код подтверждения'
            }), 400
            
        user = User.query.filter_by(username=username).first()
        if not user:
            return jsonify({
                'success': False,
                'message': 'Пользователь не найден'
            }), 404
            
        # Проверяем код подтверждения
        if str(user.confirmation_code) == str(code):
            # Обновляем статус подтверждения
            user.confirmed = 1
            db.session.commit()
            
            return jsonify({
                'success': True,
                'message': 'Регистрация успешно подтверждена'
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': 'Неверный код подтверждения'
            }), 400
            
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке кода подтверждения: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def generate_random_password(length=12):
    """Генерация случайного пароля заданной длины"""
    import string
    import random
    
    # Символы для генерации пароля
    characters = string.ascii_letters + string.digits + "!@#$%^&*"
    
    # Генерируем пароль
    password = ''.join(random.choice(characters) for i in range(length))
    
    # Проверяем, что пароль содержит хотя бы одну цифру и один специальный символ
    while (not any(c.isdigit() for c in password) or 
           not any(c in "!@#$%^&*" for c in password)):
        password = ''.join(random.choice(characters) for i in range(length))
    
    return password

@app.route('/reset_password', methods=['POST'])
def reset_password():
    if not SMTP_ENABLED:
        return jsonify(success=False, message='Восстановление по email отключено'), 503
    """Обработчик сброса пароля"""
    try:
        data = request.get_json()
        username = data.get('username')
        
        if not username:
            return jsonify({
                'success': False,
                'message': 'Не указано имя пользователя'
            }), 400
            
        # Находим пользователя
        user = User.query.filter_by(username=username).first()
        if not user:
            return jsonify({
                'success': False,
                'message': 'Пользователь не найден'
            }), 404
            
        # Генерируем новый пароль
        new_password = generate_random_password()
        
        # Хешируем новый пароль
        password_hash = generate_password_hash(new_password, method='pbkdf2:sha256', salt_length=16)
        
        # Обновляем пароль в базе данных
        user.password = password_hash
        db.session.commit()
        
        # Отправляем новый пароль на почту
        
        try:
            msg = MIMEMultipart()
            msg['From'] = SMTP_USER
            msg['To'] = user.email
            msg['Subject'] = "Восстановление пароля"
            
            body = f"""
            Здравствуйте, {username}!
            
            Вы запросили восстановление пароля на сайте Structo.
            Ваш новый пароль: {new_password}
            
            Рекомендуем сменить этот пароль после входа в систему.
            
            Если вы не запрашивали восстановление пароля, пожалуйста, немедленно свяжитесь с поддержкой.
            
            С уважением,
            Команда поддержки Pyan Inc.
            """
            msg.attach(MIMEText(body, 'plain', 'utf-8'))
            
            with smtplib.SMTP_SSL(SMTP_HOST, 465, timeout=10, context=ssl.create_default_context()) as server:
                server.login(SMTP_USER, SMTP_PASSWORD)
                server.send_message(msg)
                
            print(f"[DEBUG] Письмо с новым паролем успешно отправлено на {user.email}")
            
            return jsonify({
                'success': True,
                'message': 'Новый пароль отправлен на вашу почту',
                'email': user.email
            }), 200
            
        except Exception as e:
            print(f"[ERROR] Ошибка при отправке письма: {str(e)}")
            return jsonify({
                'success': False,
                'message': 'Ошибка при отправке письма с новым паролем'
            }), 500
            
    except Exception as e:
        print(f"[ERROR] Ошибка при сбросе пароля: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# =============================================================================
# Личный кабинет
# =============================================================================

@app.route('/account')
def account():
    """Страница личного кабинета пользователя"""
    if 'user_id' not in session:
        return redirect(url_for('main_page'))
    lang = session.get('lang', 'ru')
    return render_template('account.html', lang=lang)

@app.route('/user_profile', methods=['GET'])
def user_profile():
    """API для получения данных профиля пользователя"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Не авторизован'}), 401
    
    try:
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({'success': False, 'message': 'Пользователь не найден'}), 404
        
        return jsonify({
            'success': True,
            'username': user.username,
            'email': user.email,
            'display_name': user.display_name,
            'confirmed': user.confirmed == 1
        })
    except Exception as e:
        print(f"[ERROR] Ошибка при получении профиля: {str(e)}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/user_models', methods=['GET'])
def user_models():
    """API для получения списка моделей пользователя"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Не авторизован'}), 401
    
    try:
        user_id = session['user_id']
        models = DownloadedFile.query.filter_by(user_id=user_id).order_by(DownloadedFile.download_time.desc()).all()
        
        models_list = []
        for model in models:
            models_list.append({
                'id': model.id,
                'filename': model.filename,
                'prompt': model.prompt,
                'created_at': model.download_time.isoformat()
            })
        
        return jsonify({
            'success': True,
            'models': models_list
        })
    except Exception as e:
        print(f"[ERROR] Ошибка при получении моделей: {str(e)}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/change_password', methods=['POST'])
def change_password():
    """API для изменения пароля пользователя"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Не авторизован'}), 401
    
    try:
        data = request.get_json()
        current_password = data.get('current_password')
        new_password = data.get('new_password')
        
        if not current_password or not new_password:
            return jsonify({'success': False, 'message': 'Необходимо указать текущий и новый пароль'}), 400
        
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({'success': False, 'message': 'Пользователь не найден'}), 404
        
        # Проверка текущего пароля
        if not check_password_hash(user.password, current_password):
            return jsonify({'success': False, 'message': 'Неверный текущий пароль'}), 401
        
        # Хеширование и сохранение нового пароля
        password_hash = generate_password_hash(new_password, method='pbkdf2:sha256', salt_length=16)
        user.password = password_hash
        db.session.commit()
        
        return jsonify({'success': True, 'message': 'Пароль успешно изменен'})
    except Exception as e:
        print(f"[ERROR] Ошибка при изменении пароля: {str(e)}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/update_profile', methods=['POST'])
def update_profile():
    """API для обновления профиля пользователя"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Не авторизован'}), 401
    
    try:
        data = request.get_json()
        display_name = data.get('display_name')
        
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({'success': False, 'message': 'Пользователь не найден'}), 404
        
        # Обновление отображаемого имени
        user.display_name = display_name
        user.username = display_name
        db.session.commit()
        
        return jsonify({
            'success': True, 
            'message': 'Профиль успешно обновлен',
            'username': user.username,
            'email': user.email,
            'display_name': user.display_name
        })
    except Exception as e:
        print(f"[ERROR] Ошибка при обновлении профиля: {str(e)}")
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/subscriptions')
def subscriptions():
    if 'user_id' not in session:
        return redirect(url_for('main_page'))
    user = db.session.get(User, session['user_id'])
    subscription = user.subscription if user else 1
    return render_template('subscriptions.html', subscription=subscription)

@app.route('/pay')
def pay():
    plan = request.args.get('plan', '')
    return render_template('pay.html', plan=plan)

@app.route('/api/subscription')
def api_subscription():
    if 'user_id' not in session:
        return jsonify({'subscription': 1})
    user = db.session.get(User, session['user_id'])
    return jsonify({'subscription': user.subscription if user else 1})

@app.route('/translate', methods=['POST'])
def translate_text():

    data = request.get_json(silent=True)
    value = data.get("text") if isinstance(data, dict) else None
    if not isinstance(value, str):
        return jsonify(error="Укажите текст"), 400
    if re.search(r"[А-Яа-яЁё]", value):
        return jsonify(error="Локальный перевод отключён. Введите промпт на английском"), 503
    return jsonify(translated_text=value)


@app.route('/check_subscription')
def check_subscription():
    """Проверка статуса подписки пользователя"""
    try:
        if 'user_id' not in session:
            return jsonify({
                'subscription': 1,
            }), 200
            
        user = db.session.get(User, session['user_id'])
        if not user:
            return jsonify({
                'subscription': 1,
            }), 200
        
        return jsonify({
            'subscription': user.subscription,
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Ошибка при проверке подписки: {str(e)}")
        return jsonify({
            'error': str(e)
        }), 500

# =============================================================================
# Маршруты для конвертации 3D-моделей
# =============================================================================

@app.route('/api/formats', methods=['GET'])
def get_supported_formats():
    """Получение списка поддерживаемых форматов для конвертации"""
    formats = ModelConverter.get_supported_formats()
    return jsonify({'formats': formats}), 200

@app.route('/api/convert/<filename>', methods=['POST'])
def convert_model(filename):
    """Конвертация модели в указанный формат"""
    try:
        data = request.get_json()
        if not data or 'format' not in data:
            return jsonify({'success': False, 'error': 'Не указан формат конвертации'}), 400
        
        target_format = data['format']
        converter = ModelConverter(MODELS_FOLDER)
        try:
            result = converter.convert_model(filename, target_format)
        finally:
            converter.cleanup()
        
        if result['success']:
            # Добавляем запись о скачивании в базу данных, если пользователь авторизован
            if 'user_id' in session:
                user_id = session['user_id']
                prompt = data.get('prompt', 'Без описания')
                
                download_record = DownloadedFile(
                    user_id=user_id,
                    filename=result['filename'],
                    prompt=prompt,
                    download_time=datetime.utcnow()
                )
                db.session.add(download_record)
                db.session.commit()
            
            return jsonify(result), 200
        else:
            return jsonify(result), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/download_converted/<path:filename>')
def download_converted_file(filename):
    """Скачивание конвертированного файла"""
    return send_from_directory(MODELS_FOLDER / "converted", filename, as_attachment=True)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(host='127.0.0.1', port=5003)
