# Исторические заметки из README

## Испытание GPU от 7 декабря 2026 года

В локальной приёмке 7 декабря 2026 года воркер CUDA на GTX 1660 SUPER обработал `a red mug` за 93,5 с от запуска до выхода. Через HTTP проверены скачивание OBJ размером 21 006 515 байт, конвертация STL, статус в CRM и изоляция учётных записей. В отдельном диагностическом запуске `synthetic blue cube` дал OBJ размером 43 433 135 байт и был отклонён по лимиту. Браузерный сценарий `test_browser_tracks_explicit_fake_worker_and_downloads` использует синтетический треугольник, настоящий HTTP-клиент воркера, локальный Flask и отдельную базу PostgreSQL. В нём проверены интерфейс и скачивания.

## Восстановление метрик при переходе с прежней ревизии

При обновлении с `20261207_03` миграция `20261207_04` включает замер времени ожидания для задач в очереди с нулём попыток, без аренды и следов ошибки и без записи ручного повтора. Время первого захвата записывает воркер при фактическом захвате. Для остальных старых задач неизвестное время остаётся пустым.

Для БД, где уже применялась прежняя версия `20261207_04`, восстановите список подходящих UUID по снимку на ревизии `20261207_03` или по эквивалентной подтверждённой истории. Во время окна обслуживания примените приведённое ниже обновление в транзакции, подставив только эти UUID через параметр `:verified_ids` типа `uuid[]`. Условия в запросе повторно проверяют текущее состояние. При отсутствии надёжной истории оставьте старые строки без изменений. Уже записанные времена первого захвата и завершения сохраняются.

```sql
UPDATE generation_job AS job
SET first_claim_pending = true
WHERE job.id = ANY(:verified_ids)
  AND job.state = 'queued' AND job.attempts = 0
  AND job.lease_token IS NULL AND job.lease_expires_at IS NULL
  AND job.last_error IS NULL AND job.last_error_at IS NULL
  AND NOT job.first_claim_pending
  AND job.first_started_at IS NULL AND job.finished_at IS NULL
  AND NOT EXISTS (
      SELECT 1 FROM generation_error AS error WHERE error.job_id = job.id
  )
  AND NOT EXISTS (
      SELECT 1 FROM audit_event AS event
      WHERE event.action = 'crm_job_retried' AND lower(event.target_id) = CAST(job.id AS text)
  )
RETURNING job.id;
```
