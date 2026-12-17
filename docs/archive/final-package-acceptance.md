# Structo — обновление стенда и ручная приёмка финального пакета

## Файлы пакета

| Область | Изменённые файлы | Новые файлы |
|---|---|---|
| Сервер и данные | `app.py`, `crm.py`, `structo_db.py` | `support.py`, `migrations/versions/20261207_06_support_threads.py` |
| CRM | `templates/crm/base.html`, `templates/crm/forms.html`, `templates/crm/user.html`, `static/css/crm.css` | `templates/crm/tickets.html`, `templates/crm/ticket.html`, `templates/forbidden.html` |
| Кабинет и вход | `templates/account.html`, `templates/account_menu.html`, `templates/login.html`, `static/styles.css` | `templates/structo_brand.html`, `templates/support/base.html`, `templates/support/list.html`, `templates/support/detail.html`, `templates/support/thread.html` |
| Генератор и уведомления | `templates/main_page.html`, `templates/viewer_controls.html`, `static/scripts.js`, `static/js/model-download.js` | — |
| Проверки и инструкция | `tests/browser_secure_baseline.py`, `tests/generation_client.test.cjs`, `tests/test_crm.py`, `tests/test_generation_queue.py` | `docs/final-package-acceptance.md` |

## Схема обращений

Ревизия `20261207_06` оставляет исходное описание в `support_ticket.body`. Оно отображается первым сообщением с первоначальным автором и временем. До обновления обращения создавали администраторы, поэтому миграция присваивает таким открытиям роль `admin` и ставит `last_message_at` равным `created_at`. Исходные описания, владельцы, авторы, даты и статусы сохраняются.

Последующие ответы хранятся в `support_message`. Внешние ключи связывают ответ с обращением и пользователем. История упорядочена по времени и ID. Списки используют время последнего сообщения и ID, а индексы учитывают статус и владельца. Административные заметки остаются в отдельной таблице.

Запись ответа и смена статуса блокируют одну строку обращения до конца транзакции. При закрытии первым клиент получает 409, при отправке первым ответ остаётся в истории. Административный аудит связывает автора, обращение, время и действие, а тексты переписки хранятся в самом обращении.

Откат миграции требует, чтобы в новой таблице не было ответов, а у обращений не было клиентского авторства или статуса «В работе». Alembic откажется выполнять откат при наличии таких данных. Перед восстановлением сохраните копию текущей БД с новой перепиской.

## Обновление демонстрационного стенда

Применяйте после отдельного согласования на обновление. Проверьте отсутствие активных генераций и используйте штатный `demo.py` для этого стенда. Для команд нужен PowerShell под тем же пользователем Windows, которому доступно хранилище launcher.

```powershell
Set-Location 'D:\GitHub\modelit'
$structoPy = Join-Path (Get-Location) 'venv\structo-web\Scripts\python.exe'
$structoDemo = Join-Path $env:LOCALAPPDATA 'StructoDemo\demo.py'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $structoPy $structoDemo status
& $structoPy $structoDemo stop
if ($LASTEXITCODE -ne 0) { throw 'Проверьте штатную остановку стенда.' }
```

Следующий блок запускает PostgreSQL, сверяет принадлежность к `StructoDemo`, создаёт и проверяет резервный архив, затем применяет миграции. Реквизиты берутся из штатного хранилища. Пароль передаётся `pg_dump` только в окружении дочернего процесса. Переносите архив только в закрытое хранилище.

```powershell
@'
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

path = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location('structo_demo_launcher', path)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)
assert demo.PG_PORT == 55433 and demo.DB == 'structo_demo'
assert not demo.open_port(demo.WEB_PORT) and not demo.open_port(demo.PG_PORT)
data = demo.credentials()
demo.start_postgres(data)
with demo.pg_connect(data, owner=True) as conn:
    directory, host, port = conn.execute(
        "SELECT current_setting('data_directory'), host(inet_server_addr()), inet_server_port()"
    ).fetchone()
    assert (Path(directory).resolve(), host, port) == (demo.DATA.resolve(), '127.0.0.1', 55433)
with demo.pg_connect(data) as conn:
    before = conn.execute('SELECT version_num FROM alembic_version').fetchone()[0]
assert before in {'20261207_05', '20261207_06'}
backup = demo.HOME / 'backups' / ('final-package-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
backup.mkdir(parents=True, exist_ok=False)
archive = backup / 'structo_demo.dump'
subprocess.run([
    str(demo.PG / 'pg_dump.exe'), '--no-password', '--format=custom', '--file', str(archive),
    '--host', demo.HOST, '--port', str(demo.PG_PORT), '--username', demo.ROLE, demo.DB,
], cwd=demo.REPO, env=demo.environment() | {'PGPASSWORD': data['db']}, check=True, timeout=180)
subprocess.run([
    str(demo.PG / 'pg_restore.exe'), '--exit-on-error', '--file', os.devnull, str(archive),
], cwd=demo.REPO, env=demo.environment(), check=True, timeout=180)
print(f'Validated backup and pre-upgrade revision {before}: {archive}', flush=True)
for arguments in (('upgrade', 'head'), ('check',)):
    subprocess.run([sys.executable, '-m', 'alembic', *arguments], cwd=demo.REPO,
                   env=demo.web_env(data), check=True, timeout=180)
with demo.pg_connect(data) as conn:
    assert conn.execute('SELECT version_num FROM alembic_version').fetchone()[0] == '20261207_06'
'@ | & $structoPy - $structoDemo
if ($LASTEXITCODE -ne 0) { throw 'Обновление БД остановлено. Сверьте версию схемы перед запуском.' }
& $structoPy $structoDemo start
if ($LASTEXITCODE -ne 0) { throw 'Проверьте журналы launcher.' }
& $structoPy $structoDemo status
& $structoPy $structoDemo verify
if ($LASTEXITCODE -ne 0) { throw 'Проверьте доступность сайта и CRM.' }
Invoke-RestMethod 'http://127.0.0.1:5003/check_generator_status'
```

При ошибке остановите веб-приложение и воркер. Если ревизия осталась `20261207_05`, можно восстановить работу на предыдущем дереве `2a2d5c442` после проверки схемы. Если новая ревизия применена, сначала сохраните отдельную копию текущей БД. Для восстановления создайте отдельную пустую БД `structo_demo_recovery` в том же проверенном кластере с владельцем `structo_demo_app` и восстановите туда архив через `pg_restore --exit-on-error --single-transaction`. Проверьте ревизию, наличие старых обращений, пользователей и историю на отдельном экземпляре приложения, соответствующем ревизии восстановленной БД, прежде чем переключать launcher. Исходная БД остаётся доступной для проверки или извлечения новых сообщений.

## Ручная приёмка изменений

- Открыть административный URL без сессии, затем войти тестовым пользователем. Проверить возврат и отдельный HTTP 403 без меню CRM. В новой сессии повторить с администратором и проверить доступность страницы.
- Проверить страницу входа на узком экране, ошибку при неверном пароле и возврат на главную. В генераторе проверить логин вместо прежней надписи, обрезку длинного значения, раскрытие полного логина в меню и работу мышью, клавиатурой и касанием.
- Поставить тестовую задачу, приостановить отслеживание, открыть список и проверить промпт, дату, статус и раскрытие полного описания. Обновить вкладку и проверить восстановление. Открыть другую вкладку с отдельной задачей. Проверить, что генерация продолжается на сервере и что «Перезагрузить модель» загружает текущий OBJ без новой задачи. Открыть компактную справку управления.
- Скачать конвертированный формат, дождаться исчезновения уведомления примерно через четыре секунды, затем повторить действие до истечения первого таймера. Ошибка скачивания должна оставаться видимой до нового действия.

### Сквозной сценарий поддержки

1. Тестовый клиент открывает «Поддержку» в личном кабинете и создаёт обращение. В списке и карточке видны тема, статус и даты.
2. Администратор находит обращение фильтром CRM и открывает переписку и карточку клиента. Переводит обращение в работу и отвечает. Ответ появляется у клиента, а административная заметка доступна только в CRM.
3. Клиент отправляет дополнение, администратор видит его и закрывает обращение. Переписка остаётся доступна, поле отправки закрыто. Повторно открыть обращение может администратор.
4. Администратор открывает обращение повторно, клиент отправляет ещё одно сообщение. Проверить последовательность сообщений, записи аудита и отсутствие чужих обращений в кабинете второго клиента.
5. В карточке клиента администратор создаёт обращение от его имени. Клиент видит его в кабинете. Старое обращение, существовавшее до миграции, сохраняет автора, статус, дату и описание.

## Приёмка второго цикла

Перед `ACCEPT` остаются обязательными критерии актуального пакета `26-acceptance`. Технический журнал от 11.12.2026 подтверждает `TEST-01`, `LEG-02-live`, `GEN-01-live` и `INFRA-01-live` на предыдущей ревизии. Для актуального дерева сохраните или повторно подтвердите применимость этих доказательств, завершите физическую проверку `UX-02-live`, операторскую визуальную сверку `CRM-04-live` и комплексное независимое `CYCLE2-REVIEW`. Замечание по семантике генерации остаётся в backlog.
