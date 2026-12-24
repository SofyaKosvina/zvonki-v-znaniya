# Метрики и дашборд проекта «База знаний из расшифровок»

> Рабочий документ (согласовано в чате 21.12.2026). Стек: vLLM (Qwen3-30B-A3B-Instruct-2507, AWQ 4-bit; RTX 4090 24 ГБ — целевое железо, A100 80 ГБ — запас) + FastAPI-приложение + Prometheus + Grafana + DCGM Exporter, всё в Docker Compose на арендованном сервере immers.cloud. Доступ к приложению и Grafana — только через SSH-туннель (как в учебном видео).

## 1. Три уровня метрик

1. **LLM / сервинг** — как работает модель и GPU (vLLM `/metrics` + DCGM Exporter). Нужны, чтобы видеть скорость, очереди, деградацию и узкие места.
2. **Пайплайн / приложение** — как идут задания: батчи, ошибки парсинга, склейка, покрытие, длительность, стоимость (собственные метрики FastAPI-приложения `/metrics`).
3. **Бизнес / качество** — что получает пользователь: время до готовой базы, полнота, противоречия, принятие экспертом, стоимость на 100 звонков. Часть считается автоматически из пайплайна, часть — офлайн-оценкой на золотой выборке.

---

## 2. LLM-метрики (vLLM, Prometheus)

Названия метрик зависят от версии vLLM — при развёртывании сверяемся с фактическим выводом `http://vllm:8000/metrics` и строим панели по реальным именам.

**Скорость и нагрузка**
- Request rate (RPS): `sum(rate(vllm:request_success_total[1m]))`
- Output throughput, ток/с: `sum(rate(vllm:generation_tokens_total[1m]))`
- Input throughput, ток/с: `sum(rate(vllm:prompt_tokens_total[1m]))`
- Скорость на один запрос: generation_tokens / время генерации
- Число активных и ожидающих запросов: `vllm:num_requests_running`, `vllm:num_requests_waiting`

**Латентность (гистограммы, считаем p50 / p95 / p99)**
- TTFT — время до первого токена: `vllm:time_to_first_token_seconds_bucket`
- TPOT / ITL — время на выходной токен (между токенами): `vllm:time_per_output_token_seconds_bucket`
- E2E latency запроса: `vllm:e2e_request_latency_seconds_bucket`
- Время в очереди: `vllm:request_queue_time_seconds_bucket`
- Разбивка prefill / decode: `vllm:request_prefill_time_seconds_bucket`, `vllm:request_decode_time_seconds_bucket` (в видео — «Inference Stage Breakdown», Compute Bound vs Memory Bound)

**Память и кэш**
- Заполнение KV-кэша: `vllm:kv_cache_usage_perc` (0–1) — главный индикатор риска вытеснений и троттлинга
- Prefix cache: доля попаданий = hits / queries (`vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`; проверить имена). У нас системный промпт одинаковый во всех батчах → ожидаем высокий hit rate
- Preemptions (вытеснения): `vllm:num_preemptions_total`
- Распределение размеров промпта и генерации: `vllm:request_prompt_tokens_bucket`, `vllm:request_generation_tokens_bucket`

**Надёжность**
- Success rate: `rate(vllm:request_success_total{finished_reason="stop"}[5m]) / rate(vllm:request_success_total[5m])`
- Обрывы по длине: `finished_reason="length"` — сигнал, что батч надо делить
- Ошибки/аборты: `finished_reason="abort"` / ошибки HTTP на стороне приложения

**GPU (DCGM Exporter, `dcgm-exporter:9400/metrics`)**
- `DCGM_FI_DEV_GPU_UTIL` — загрузка GPU, %
- `DCGM_FI_DEV_FB_USED` / `DCGM_FI_DEV_FB_FREE` — видеопамять
- `DCGM_FI_DEV_POWER_USAGE` — потребление, Вт
- `DCGM_FI_DEV_GPU_TEMP` — температура
- `DCGM_FI_DEV_SM_CLOCK`, `DCGM_FI_DEV_MEM_CLOCK` — частоты
- (опционально) ошибки ECC, PCIe/NVLink

**Хост (node_exporter, опционально):** CPU, RAM, диск (свободное место под модель/результаты), сеть.

---

## 3. Метрики пайплайна / приложения (собственные, `/metrics` FastAPI)

Принцип: **не метим job_id в Prometheus** (высокая кардинальность); детали по заданиям — в SQLite и логах; в метриках — агрегаты.

**Задания**
- `kb_jobs_started_total`
- `kb_jobs_finished_total{status="done|partial|failed|cancelled"}`
- `kb_jobs_in_queue` (gauge), `kb_jobs_running` (gauge)
- `kb_job_duration_seconds{stage="total|map|reduce|export"}` — гистограмма
- `kb_job_coverage_ratio` — гистограмма наблюдений по завершённым заданиям; `kb_last_job_coverage_ratio` — gauge последнего задания

**Загрузка файлов**
- `kb_files_total{result="accepted|rejected"}`
- `kb_files_rejected_total{reason="too_large|empty|encoding|binary|no_text|limit_files|limit_total_size"}`
- `kb_upload_bytes_total`

**Звонки и результат**
- `kb_calls_total` — обработано звонков/документов
- `kb_calls_without_pairs_total`
- `kb_topics_count` — гистограмма (цель 6–12)
- `kb_result_rows{kind="pairs|contradictions|recommendations"}` — гистограмма по завершённым заданиям
- `kb_contradictions_total{type="фактическое|контекстное|потенциальное|ошибка ASR"}`
- `kb_quotes_checked_total`, `kb_quotes_not_found_total` — проверка дословности цитат

**Батчи и вызовы LLM**
- `kb_batches_total{stage="map|reduce_themes|reduce_merge|validate",status="ok|split|failed"}`
- `kb_batch_retries_total`
- `kb_llm_requests_total{stage="map|reduce|themes|repair",status="ok|error|timeout|invalid|truncated"}`
- `kb_llm_request_duration_seconds{stage}` — гистограмма
- `kb_llm_tokens_total{stage,kind="prompt|completion"}` — из usage ответа vLLM
- `kb_parse_errors_total{kind="missing_marker|bad_header|bad_columns|empty|newline_in_cell|broken_csv"}`
- `kb_validation_errors_total{rule="topics_range|topic_consistency|min_sources|no_newlines|id_format|..."}`
- `kb_repair_calls_total{result="fixed|failed"}`

**Стоимость (оценка)**
- `kb_price_per_hour_rub` — gauge-константа тарифа (например, 212.54)
- `kb_gpu_cost_estimate_rub_total` — счётчик: длительность задания (с) × цена/3600

---

## 4. Бизнес-метрики

**Главная бизнес-цель из драфта:** сократить подготовку базы знаний клиента с месяца ручного труда до часов машинной обработки.

**Скорость и экономика**
- Time-to-KB: время от загрузки файлов до готового ZIP — p50 / p95 (`kb_job_duration_seconds{stage="total"}`)
- Ускорение vs ручной процесс: базовая линия (месяц) / факт. время
- Стоимость одного задания: `kb_job_duration_seconds × тариф` (панель «последнее задание», «за сутки/неделю»)
- Стоимость на 100 звонков: стоимость / число звонков × 100
- Стоимость на 1000 токенов и токенов на звонок (из `kb_llm_tokens_total`)

**Полнота и объём базы**
- Обработано звонков/файлов; уникальных разговоров после дедупликации
- Покрытие исходных данных, % (`kb_last_job_coverage_ratio`, график по заданиям)
- Звонков без содержательных пар и их доля (причины — в резюме)
- Уникальных пар «вопрос–ответ» и пар на 100 звонков
- Число тем (норма 6–12)
- Противоречия: всего и по типам (фактические / контекстные / потенциальные / ошибка ASR) и по серьёзности; доля противоречий на 100 пар
- Рекомендации: количество и приоритеты

**Надёжность сервиса**
- Доля успешных заданий: done / все (и отдельно partial, failed)
- Доля батчей с ретраем/делением/ошибкой
- Доля ответов модели, прошедших валидацию с первого раза
- Доля цитат, найденных в источнике
- (опц.) время доступности приложения за сессию

**Пользовательская приёмка (заполняется вручную/офлайн)**
- Доля карточек/пар, принятых экспертом без правок
- Полнота базы: на наборе 50–100 типовых вопросов доля «отвечает / частично / не отвечает»
- Консистентность: одинаковый вопрос → одинаковый ответ (доля совпадений)
- Число подключений/выгрузок за период (использование)

---

## 5. LLM-метрики качества (офлайн-оценка на золотой выборке)

Считаются скриптом оценки `scripts/eval_gold.py` на размеченном наборе (исходные расшифровки + ручная разметка), не в реальном времени. Сопоставление приближённое: эмбеддинги вопросов + совпадение стеммированных слов вопроса и ответа; скрипт печатает TP / FP / FN, Recall, Precision, F1 и ложные пары на диалогах без эталонных знаний. Отправка результатов в Prometheus через Pushgateway и расширенный `eval_runner.py` (оговорки, цитаты, противоречия) — следующий этап; сейчас результаты фиксируются вручную в отчёте и презентации.

Метки: `model`, `prompt_version`, `dataset`.

- **Валидность формата:** доля ответов, где ровно 4 CSV с правильными заголовками/колонками, без пустых строк и переносов в ячейках, темы согласованы — %
- **Precision / Recall / F1 извлечения пар** (семантическое совпадение вопроса и ответа с эталоном; совпадение темы; оговорки учтены)
- **Сохранность оговорок:** доля оговорок эталона, дошедших до итоговой карточки/пары
- **Точность нормализации терминов** (если применимо)
- **Верность цитат:** доля цитат, дословно найденных в исходном тексте (с учётом [ПДн])
- **Галлюцинации:** доля пар без опоры на источник / с несуществующим источником (цель 0)
- **Противоречия:** precision и recall на золотом наборе; доля ложных противоречий
- **Консистентность:** доля одинаковых ответов на дублирующиеся вопросы (внутри одного прогона и между прогонами)
- **Дедупликация:** доля оставшихся смысловых дублей в вопрос-ответ.csv
- **Устойчивость к ASR-ошибкам:** качество на звонках с шумом/ошибками распознавания
- **Покрытие корпуса** при батчинге: % обработанных токенов/звонков
- **Средние токены/время на один звонок** по стадиям map / глобальный слой

**Текущая оценка (18 исходных размеченных диалогов, 44 эталонные пары, 61 предсказанная пара):** TP 25, FP 36, FN 19, Recall 56,8%, Precision 41,0%, F1 0,476; ложных пар на диалогах без знаний — 0. Сопоставление приближённое, часть FP может быть валидными фактами вне краткой разметки; для пилота этого недостаточно (нужна экспертная проверка и рост полноты/точности).

---

## 6. Дашборд в Grafana (как в видео, но автоматизированно)

**Что было в видео (для ориентира):** vLLM отдаёт метрики Prometheus на `:8000/metrics`; Prometheus собирает их; Grafana (порт 3000) подключается к Prometheus и импортирует готовый дашборд vLLM с grafana.com; плитки: Request/Generation rate, TTFT, System efficiency, Success rate, E2E latency (персентили), Prefill/Decode breakdown, TPOT/ITL, Prefix Cache Savings, размер контекста, KV-кэш; GPU — через nvidia-smi; было замечание: **закрывать порт /metrics от внешнего доступа**.

**Как сделаем у себя**
- Контейнеры: `vllm`, `app`, `dcgm-exporter`, `node-exporter`, `prometheus`, `grafana`, `pushgateway` (для eval-метрик). Наружу (через SSH-туннель) — только `app:8080` и `grafana:3000`. Прометей, vLLM, метрики — только внутри docker-сети; порт модели на хост не публикуем.
- `docker-compose.yml`: `prometheus` монтирует `prometheus.yml`; `grafana` монтирует `provisioning/datasources` и `provisioning/dashboards` — все дашборды и источник данных появляются сами, без ручного импорта.
- Prometheus: `--storage.tsdb.retention.time=7d`, volume для данных; scrape interval 15 s (vLLM, DCGM), 30 s (app, node).
- Доступ: `ssh -L 8080:localhost:8080 -L 3000:localhost:3000 user@IP`; приложение — `http://localhost:8080`, Grafana — `http://localhost:3000` (admin-пароль из `.env`).
- Один раз при настройке: проверяем реальные имена метрик vLLM, базовый дашборд vLLM с grafana.com адаптируем под версию и кладём JSON в репозиторий.

**Дашборды (5 шт.)**
1. **LLM Serving (vLLM)** — RPS, generation/prompt throughput, TTFT p50/p95/p99, TPOT/ITL, E2E latency, queue time, running/waiting, KV-cache usage, prefix cache hit rate, prefill/decode breakdown, finish reasons, context sizes.
2. **GPU & Host** — утилизация, память, мощность, температура, частоты, CPU/RAM/диск/сеть.
3. **Пайплайн** — задания (started/finished по статусам), in queue/running, длительность по стадиям, батчи (ok/split/failed), ретраи, ошибки парсинга/валидации, вызовы LLM по стадиям, токены, покрытие, строки результата.
4. **Бизнес** — Time-to-KB p50/p95, ускорение vs ручной процесс, звонки/пары/темы/противоречия (по типам/серьёзности), покрытие, звонки без пар, стоимость задания и стоимость на 100 звонков, доля успешных/частичных/проваленных заданий, блок «Последнее задание».
5. **Качество LLM (офлайн)** — F1/P/R, сохранность оговорок, верность цитат, галлюцинации, precision/recall противоречий, консистентность, валидность формата по версиям модели/промпта.

**Примеры PromQL-панелей**
```promql
# RPS к модели
sum(rate(vllm:request_success_total[1m]))
# Выходные токены в секунду
sum(rate(vllm:generation_tokens_total[1m]))
# TTFT p95
histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
# TPOT p95
histogram_quantile(0.95, sum by (le) (rate(vllm:time_per_output_token_seconds_bucket[5m])))
# KV-кэш
avg(vllm:kv_cache_usage_perc)
# Запросы в очереди
sum(vllm:num_requests_waiting)
# Доля успешных заданий за сутки
sum(increase(kb_jobs_finished_total{status="done"}[1d])) / sum(increase(kb_jobs_finished_total[1d]))
# Time-to-KB p95 за сутки
histogram_quantile(0.95, sum by (le) (rate(kb_job_duration_seconds_bucket{stage="total"}[1d])))
# Оценка стоимости за сутки, ₽
sum(increase(kb_gpu_cost_estimate_rub_total[1d]))
# Стоимость на 100 звонков (по последнему заданию)
kb_price_per_hour_rub * kb_last_job_duration_seconds / 3600 / clamp_min(kb_last_job_calls, 1) * 100
# GPU utilization (DCGM)
avg(DCGM_FI_DEV_GPU_UTIL)
# GPU memory used / total
DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)
```

**Алерты (опционально, Grafana Alerting или Prometheus rules)**
- `vllm` недоступен > 2 мин
- p95 TTFT > 15 с или очередь > 2 запросов дольше 5 мин
- KV-cache usage > 90% длительно
- Температура GPU > 85 °C, память > 95%
- Доля проваленных заданий за день > 20%
- Диск > 85%

---

## 7. Ограничения и нюансы

- Метрики Prometheus живут, пока запущен сервер; при удалении/пересоздании инстанса история теряется. Источник правды по заданиям — SQLite (`jobs`), метрики — для мониторинга и демонстрации.
- Тариф в `kb_price_per_hour_rub` — константа из `.env`; фактический счёт immers.cloud может отличаться (простои, диски, НДС и т.п.), это оценка.
- Качество извлечения (F1 и т.п.) нельзя честно мерить в реальном времени — только офлайн на золотой выборке; в пайплайне живьём доступны валидность формата, покрытие, верность цитат, доля ретраев/ошибок.
- Названия метрик vLLM меняются между версиями — финальные PromQL правим после первого запуска по факту `/metrics`.
- Панели Grafana — внутренний инструмент для нас и защиты проекта; пользователь на странице приложения видит только один ползунок 0–100% и автозагрузку результата.
