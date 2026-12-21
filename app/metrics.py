"""Метрики Prometheus для приложения (см. docs/metrics.md)."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Задания
JOBS_STARTED = Counter("kb_jobs_started_total", "Запущено заданий")
JOBS_FINISHED = Counter("kb_jobs_finished_total", "Завершено заданий", ["status"])
JOBS_IN_QUEUE = Gauge("kb_jobs_in_queue", "Заданий в очереди")
JOBS_RUNNING = Gauge("kb_jobs_running", "Заданий выполняется")
JOB_DURATION = Histogram(
    "kb_job_duration_seconds",
    "Длительность задания по стадиям",
    ["stage"],
    buckets=(5, 15, 30, 60, 120, 300, 600, 1200, 2400, 3600, 7200),
)
JOB_COVERAGE = Histogram(
    "kb_job_coverage_ratio",
    "Доля обработанных исходных данных (0..1)",
    buckets=(0.1, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
JOB_COVERAGE_GAUGE = Gauge("kb_last_job_coverage_ratio", "Покрытие последнего задания (0..1)")

# Загрузка файлов
FILES_TOTAL = Counter("kb_files_total", "Файлы при загрузке", ["result"])
FILES_REJECTED = Counter("kb_files_rejected_total", "Отклонённые файлы", ["reason"])

# Звонки и результат
CALLS_TOTAL = Counter("kb_calls_total", "Обработано звонков/документов")
CALLS_WITHOUT_PAIRS = Counter("kb_calls_without_pairs_total", "Звонки без содержательных пар")
TOPICS_COUNT = Histogram("kb_topics_count", "Число выделенных тем", buckets=(1, 3, 6, 8, 10, 12, 15, 20, 30))
RESULT_ROWS = Histogram(
    "kb_result_rows",
    "Число строк результата по видам",
    ["kind"],
    buckets=(0, 1, 5, 10, 25, 50, 100, 200, 500, 1000),
)
CONTRADICTIONS_TOTAL = Counter("kb_contradictions_total", "Противоречия по типам", ["type"])

# Батчи и вызовы LLM
BATCHES_TOTAL = Counter("kb_batches_total", "Батчи по стадиям и статусам", ["stage", "status"])
BATCH_RETRIES = Counter("kb_batch_retries_total", "Повторы батчей")
LLM_REQUESTS = Counter("kb_llm_requests_total", "Вызовы LLM по стадиям и статусам", ["stage", "status"])
LLM_DURATION = Histogram(
    "kb_llm_request_duration_seconds",
    "Длительность вызовов LLM",
    ["stage"],
    buckets=(0.5, 1, 2, 5, 10, 20, 40, 60, 120, 300, 600, 900),
)
LLM_TOKENS = Counter("kb_llm_tokens_total", "Токены LLM", ["stage", "kind"])
PARSE_ERRORS = Counter("kb_parse_errors_total", "Ошибки парсинга ответов", ["kind"])
VALIDATION_ERRORS = Counter("kb_validation_errors_total", "Замечания валидации", ["rule"])

# Стоимость (оценка)
PRICE_PER_HOUR = Gauge("kb_price_per_hour_rub", "Тариф GPU, ₽/час")
GPU_COST_ESTIMATE = Counter("kb_gpu_cost_estimate_rub_total", "Оценка стоимости GPU-времени, ₽")


def init_metrics(price_per_hour: float) -> None:
    """Инициализирует метрики, зависящие от настроек (тариф GPU)."""
    PRICE_PER_HOUR.set(price_per_hour)
