"""Настройки приложения (читаются из переменных окружения)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    """Читает целочисленную настройку из переменной окружения (при ошибке — значение по умолчанию)."""
    v = os.getenv(name)
    try:
        return int(v) if v not in (None, "") else default
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    """Читает дробную настройку из переменной окружения (при ошибке — значение по умолчанию)."""
    v = os.getenv(name)
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


@dataclass
class Settings:
    # LLM / vLLM
    """Настройки сервиса: параметры vLLM, лимиты загрузки, таймауты, тариф и пути к данным."""
    vllm_base_url: str = field(default_factory=lambda: os.getenv("VLLM_BASE_URL", "http://vllm:8000/v1"))
    vllm_model: str = field(default_factory=lambda: os.getenv("VLLM_MODEL", "qwen3-30b-a3b"))
    vllm_api_key: str = field(default_factory=lambda: os.getenv("VLLM_API_KEY", "dummy"))
    max_model_len: int = field(default_factory=lambda: _int("MAX_MODEL_LEN", 65536))
    max_output_tokens: int = field(default_factory=lambda: _int("MAX_OUTPUT_TOKENS", 16384))
    batch_doc_tokens: int = field(default_factory=lambda: _int("BATCH_DOC_TOKENS", 20000))
    merge_input_tokens: int = field(default_factory=lambda: _int("MERGE_INPUT_TOKENS", 14000))
    map_concurrency: int = field(default_factory=lambda: max(1, _int("MAP_CONCURRENCY", 3)))
    reduce_concurrency: int = field(default_factory=lambda: max(1, _int("REDUCE_CONCURRENCY", 2)))
    reduce_mode: str = field(default_factory=lambda: (os.getenv("REDUCE_MODE", "full") or "full").strip().lower())
    decision_max_tokens: int = field(default_factory=lambda: _int("DECISION_MAX_TOKENS", 8000))
    recommendations_max: int = field(default_factory=lambda: max(1, _int("RECOMMENDATIONS_MAX", 25)))
    recommendations_group_size: int = field(
        default_factory=lambda: max(5, _int("RECOMMENDATIONS_GROUP_SIZE", 80))
    )
    map_rec_max: int = field(default_factory=lambda: max(1, _int("MAP_REC_MAX", 2)))
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 900.0))
    llm_max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 3))
    repair_attempts: int = field(default_factory=lambda: _int("REPAIR_ATTEMPTS", 2))
    max_split_depth: int = field(default_factory=lambda: _int("MAX_SPLIT_DEPTH", 3))
    temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.2))

    # Пути
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))))
    prompts_dir: Path = field(default_factory=lambda: Path(os.getenv("PROMPTS_DIR", str(BASE_DIR / "prompts"))))

    # Лимиты загрузки
    max_files: int = 100
    max_zip_files: int = 300
    max_file_size: int = 5 * 1024 * 1024
    max_total_size: int = 50 * 1024 * 1024
    max_zip_size: int = 30 * 1024 * 1024
    retention_days: int = 7
    max_queue: int = 5
    max_job_seconds: int = 7200

    # Экономика
    price_per_hour_rub: float = field(default_factory=lambda: _float("PRICE_PER_HOUR_RUB", 212.54))

    def ensure_dirs(self) -> None:
        """Создаёт каталог данных, если его ещё нет."""
        self.data_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
