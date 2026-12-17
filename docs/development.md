# Разработка Structo

## Окружения и зависимости

На Windows веб-приложение работает в `venv/structo-web`. Используйте Python 3.11 и зависимости из [requirements-web.txt](../requirements-web.txt). [requirements.txt](../requirements.txt) подключает тот же набор. Для GPU-воркера используется отдельное окружение `venv` и [requirements-gpu.txt](../requirements-gpu.txt). Для него нужны совместимые CUDA-сборки PyTorch и torchvision и локальный кеш весов Shap-E и CLIP.

Для перевода нужны подготовленные CTranslate2 и SentencePiece, а также совместимая модель Marian ru→en. `STRUCTO_TRANSLATION_MODEL` указывает на абсолютный локальный каталог с папкой `model` и файлами `source.spm` и `target.spm`.

## Новая среда

Подготовьте пустую базу PostgreSQL 17 на выделенном loopback-экземпляре и отдельную роль-владельца. Для рабочего демонстрационного стенда действует [порядок эксплуатации](operations.md). Историческая SQLite `instance/users.db` приложению для запуска не нужна.

Из корня репозитория установите веб-зависимости в подготовленное окружение:

```powershell
venv/structo-web/Scripts/python.exe -m pip install -r requirements-web.txt
```

В сеансе веб-приложения установите `STRUCTO_DATABASE_URL` в формате `postgresql+psycopg://роль:пароль@127.0.0.1:порт/база`. Используйте фактический порт выделенного экземпляра, а специальные символы в пароле кодируйте для URL. Если нужен воркер, задайте один и тот же `STRUCTO_WORKER_TOKEN` в обоих сеансах. Токен состоит из 64 строчных шестнадцатеричных символов. При необходимости задайте постоянный `STRUCTO_SECRET_KEY` длиной от 32 байт. Без него приложение создаёт ключ на время процесса.

```powershell
venv/structo-web/Scripts/python.exe -m alembic upgrade head
venv/structo-web/Scripts/python.exe -m alembic check
venv/structo-web/Scripts/python.exe -m flask --app app bootstrap-admin --username demo-admin --email demo-admin@example.invalid
venv/structo-web/Scripts/python.exe app.py
```

Выполняйте `bootstrap-admin` один раз для новой базы. Команда интерактивно запрашивает пароль. В отдельном сеансе с тем же токеном запустите воркер командой `venv/Scripts/python.exe generation_worker.py`. Воркеру нужен HTTP-доступ к Flask, строка подключения к PostgreSQL ему не нужна.

## Модули и миграции

- `app.py` обслуживает страницы, сессии, API воркера и доступ к артефактам. `crm.py` и `support.py` содержат отдельные группы маршрутов.
- `generation_queue.py` управляет задачами и арендой. `generation_worker.py` запускает попытку через `generation_process.py` и сообщает результат. `shape_server.py` содержит генератор Shap-E. `generation_artifacts.py`, `generation_export.py` и `model_converter.py` обслуживают файлы и форматы.
- `structo_db.py` содержит модели SQLAlchemy, а `migrations/versions/` — ревизии Alembic. Текущая вершина схемы — `20261216_07`. Проверяйте новые миграции сначала на одноразовой базе. Перед обновлением сохраните проверяемую копию рабочей базы.

## Автоматические тесты

В веб-окружении нужны pytest и Playwright, для браузерных сценариев — локальный Chrome. Для Edge можно задать `STRUCTO_BROWSER_CHANNEL=msedge`. Для клиентских тестов нужен Node.js. Укажите `STRUCTO_TEST_DATABASE_URL` для пустой одноразовой PostgreSQL 17 с именем базы, оканчивающимся на `_test`. Полная проверка требует фактического прохождения интеграции, включая [миграции, сохранность данных и вход](../tests/test_postgres_foundation.py). При отсутствии тестового URL проверки PostgreSQL могут быть пропущены.

```powershell
venv/structo-web/Scripts/python.exe -m pytest -q -p no:cacheprovider -o "python_files=test_*.py *_test.py browser_*.py" tests
node --test tests/generation_client.test.cjs
git diff --check
```

Сценарии генерации в этом наборе используют синтетические данные. Прежние диагностические скрипты в корне не входят в коллекцию `tests/`.
