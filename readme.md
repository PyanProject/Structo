# Structo CRM

Демонстрационная версия Structo с Flask, Jinja и Three.js. Веб-интерфейс работает на loopback. Shap-E запускается отдельной командой.

## Локальный запуск

```powershell
venv/structo-web/Scripts/python.exe app.py
```

Откройте `http://127.0.0.1:5003`. По умолчанию используется временная SQLite в памяти. Для сохранения синтетических данных задайте `STRUCTO_LOCAL_DB` с путём к отдельному файлу SQLite до запуска. Архивная база `instance/users.db` зарезервирована.

Для демонстрации входа создайте синтетического пользователя через Flask shell с отдельной базой разработки. Перед этой командой укажите тот же `STRUCTO_LOCAL_DB`, который использует локальный сервер.

```powershell
venv/structo-web/Scripts/python.exe -m flask --app app shell
```

```python
from getpass import getpass
from werkzeug.security import generate_password_hash
from app import User, db, init_local_db, user_artifact_directory
init_local_db()
user = User(username="demo", email="demo@example.invalid", password=generate_password_hash(getpass(), method="pbkdf2:sha256"))
db.session.add(user)
db.session.commit()
print(user_artifact_directory(user))
```

Создайте выведенный каталог `instance/artifacts/<namespace>/<user_id>/` и скопируйте туда синтетический OBJ для тестовой учётной записи. Пространство имён хранится в SQLite. Каждый запуск с базой в памяти и каждый новый SQLite-файл получают своё пространство имён. Имя OBJ должно содержать латинские буквы, цифры, дефисы или подчёркивания и начинаться с буквы или цифры. Модель появится в личном кабинете. Конвертация сохраняет файлы в папку `converted` внутри каталога владельца. Three.js r128 загружается локально из `static/vendor`.

Ключ подписи сессий генерируется при запуске. Через `STRUCTO_SECRET_KEY` можно задать случайный ключ длиной от 32 байт. При перезапуске требуется повторный вход. Для loopback HTTPS можно включить флаг Secure через `STRUCTO_SECURE_COOKIES=1`. При штатном локальном HTTP используйте настройки по умолчанию. Веб-генерация, операции по email и оплата отключены.

## Shap-E CLI

```powershell
venv/Scripts/python.exe shape_server.py "a small blue cube" --steps 8 --name demo-cube
```

CLI сохраняет OBJ в `output`. Для просмотра скопируйте выбранный синтетический OBJ в каталог тестового пользователя.

## Проверки

```powershell
venv/structo-web/Scripts/python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Регрессионные проверки используют SQLite в памяти и временные файлы с синтетическими данными. Устаревшие тестовые скрипты в корне не входят в этот запуск.

Браузерные проверки используют Playwright и локально установленный Chrome в фоновом режиме. Для Microsoft Edge задайте `STRUCTO_BROWSER_CHANNEL=msedge`.

```powershell
venv/structo-web/Scripts/python.exe -m unittest discover -s tests -p "browser_secure_baseline.py" -v
```
