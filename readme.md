# Structo CRM

Демонстрационная версия Structo с Flask, Jinja и Three.js. Веб-интерфейс работает на loopback. Shap-E запускается отдельной командой.

## Локальный запуск

Используйте локальный PostgreSQL 17 и пустую базу для синтетических данных. В локальном `psql` с правами администратора создайте роль и базу. Команда `\password` запрашивает пароль интерактивно.

```sql
CREATE ROLE structo_demo LOGIN;
\password structo_demo
CREATE DATABASE structo_demo OWNER structo_demo;
```

Перед запуском задайте `STRUCTO_DATABASE_URL` в той же сессии PowerShell. Введите URL вида `postgresql+psycopg://structo_demo:<пароль>@127.0.0.1:5432/structo_demo`. Специальные символы в пароле должны быть закодированы для URL.

```powershell
venv/structo-web/Scripts/python.exe -m pip install -r requirements-web.txt
$structoUrl = Read-Host "STRUCTO_DATABASE_URL" -AsSecureString
$env:STRUCTO_DATABASE_URL = [System.Net.NetworkCredential]::new('', $structoUrl).Password
venv/structo-web/Scripts/python.exe -m alembic upgrade head
venv/structo-web/Scripts/python.exe -m flask --app app bootstrap-admin --username demo-admin --email demo-admin@example.invalid
venv/structo-web/Scripts/python.exe app.py
```

Откройте `http://127.0.0.1:5003` и войдите с паролем, введённым при создании администратора. Схема создаётся и обновляется Alembic. Архивная SQLite `instance/users.db` зарезервирована.

Для просмотра синтетического OBJ узнайте путь к каталогу пользователя через Flask shell в той же сессии PowerShell.

```powershell
venv/structo-web/Scripts/python.exe -m flask --app app shell
```

```python
from app import User, user_artifact_directory
user = User.query.filter_by(username="demo-admin").one()
print(user_artifact_directory(user))
```

Создайте выведенный каталог `instance/artifacts/<namespace>/<user_id>/` и скопируйте туда синтетический OBJ для тестовой учётной записи. Пространство имён создаётся миграцией и хранится в PostgreSQL. Имя OBJ должно содержать латинские буквы, цифры, дефисы или подчёркивания и начинаться с буквы или цифры. Модель появится в личном кабинете. Конвертация сохраняет файлы в папку `converted` внутри каталога владельца. Three.js r128 загружается локально из `static/vendor`.

Ключ подписи сессий генерируется при запуске. Через `STRUCTO_SECRET_KEY` можно задать случайный ключ длиной от 32 байт. При перезапуске требуется повторный вход. Для loopback HTTPS можно включить флаг Secure через `STRUCTO_SECURE_COOKIES=1`. При штатном локальном HTTP используйте настройки по умолчанию. Операции по email и оплата отключены.

## Очередь генерации

Задайте один случайный токен из 64 строчных шестнадцатеричных символов в обеих сессиях PowerShell. Выполните эти команды перед запуском Flask и перед запуском воркера.

```powershell
$structoWorkerSecret = Read-Host "STRUCTO_WORKER_TOKEN" -AsSecureString
$env:STRUCTO_WORKER_TOKEN = [System.Net.NetworkCredential]::new('', $structoWorkerSecret).Password
```

Для веб-приложения примените `alembic upgrade head` и запустите Flask, как указано выше. В отдельной сессии запустите воркер из GPU-окружения с имеющимся локальным кешем весов Shap-E и CLIP.

```powershell
venv/Scripts/python.exe generation_worker.py
```

После входа форма генерации ставит задачу в очередь. Страница отслеживает состояние по идентификатору и показывает OBJ после завершения. Воркера можно запускать после постановки задач. Он опрашивает Flask через loopback и продлевает аренду каждые 15 секунд. Аренда действует 60 секунд, а число попыток ограничено тремя. У каждой попытки есть свой идентификатор аренды. Итоговый OBJ сохраняется в закрытом каталоге владельца. Воркер принимает параметры `--port` для локального тестового сервера и `--once` для обработки одной задачи. Для отдельного запуска Shap-E CLI остановите воркер, чтобы освободить GPU.

## Shap-E CLI

```powershell
venv/Scripts/python.exe shape_server.py "a small blue cube" --steps 8 --name demo-cube
```

CLI сохраняет OBJ в `output`. Для просмотра скопируйте выбранный синтетический OBJ в каталог тестового пользователя.

## Ручная приёмка на GPU

1. Используйте локальную демонстрационную базу PostgreSQL 17 с миграциями и синтетической учётной записью, как описано выше. Запустите Flask на `127.0.0.1:5003` с отдельным `STRUCTO_WORKER_TOKEN`. Задайте тот же токен в сеансе GPU. Для проверки `--once` нужна пустая очередь перед постановкой задачи.
2. Откройте `http://127.0.0.1:5003/generate`, войдите и отправьте синтетический промпт `a small blue cube`. Дождитесь статуса ожидания в очереди.
3. Проверьте наличие локального кэша Shap-E и CLIP. В сеансе GPU выполните `venv/Scripts/python.exe generation_worker.py --once`. Используется общая с CLI функция генерации с восемью шагами, одним образцом и последовательной загрузкой моделей. Проверьте статус генерации, затем перезагрузите страницу и убедитесь, что она продолжает отслеживать ту же задачу.
4. Дождитесь выхода воркера с кодом 0 и появления модели в Three.js. Проверьте скачивание исходного OBJ в личном кабинете и конвертацию в STL на странице генерации. В приватном окне проверьте, что URL OBJ требует входа. Зафиксируйте фактический результат и время запуска. Если CUDA или кэш недоступны, зафиксируйте блокировку ручной проверки.

В тесте `test_browser_tracks_explicit_fake_worker_and_downloads` подменена только функция Shap-E. Тест использует настоящий HTTP-клиент воркера, локальный Flask и отдельную базу PostgreSQL, отображает синтетический треугольник и проверяет скачивания. Этот запуск не измеряет время генерации или потребление памяти GPU.

## Проверки

Для интеграционного теста создайте отдельную пустую базу PostgreSQL 17 с именем, оканчивающимся на `_test`. Например, выполните `CREATE DATABASE structo_demo_test OWNER structo_demo;` в локальном `psql`. Укажите её URL в `STRUCTO_TEST_DATABASE_URL`. Тест выполняет миграции и удаляет свою временную схему. При отсутствии переменной этот тест пропускается.

```powershell
$structoTestUrl = Read-Host "STRUCTO_TEST_DATABASE_URL" -AsSecureString
$env:STRUCTO_TEST_DATABASE_URL = [System.Net.NetworkCredential]::new('', $structoTestUrl).Password
venv/structo-web/Scripts/python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Проверки предыдущего этапа используют SQLite в памяти и временные файлы с синтетическими данными. Устаревшие тестовые скрипты в корне не входят в этот запуск.

Браузерные проверки используют Playwright и локально установленный Chrome в фоновом режиме. Для Microsoft Edge задайте `STRUCTO_BROWSER_CHANNEL=msedge`.

```powershell
venv/structo-web/Scripts/python.exe -m unittest discover -s tests -p "browser_secure_baseline.py" -v
```
