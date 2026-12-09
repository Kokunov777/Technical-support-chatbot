"""Конфигурация приложения.

Все настройки читаются из переменных окружения (файл .env поддерживается).
Значения по умолчанию подобраны так, чтобы приложение запускалось полностью
офлайн: локальные эмбеддинги (TF-IDF + LSA) и экстрактивный генератор ответов.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv не является критичной зависимостью
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - fallback for minimal environments
    load_dotenv = None


ROOT_DIR = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    # override=False — переменные, переданные в окружение, имеют приоритет
    load_dotenv(ROOT_DIR / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name, "1" if default else "0").lower()
    return value in {"1", "true", "yes", "on", "да"}


def _env_path(name: str, default: Path) -> Path:
    raw = _env(name)
    if not raw:
        return default
    path = Path(raw)
    return path if path.is_absolute() else (ROOT_DIR / path)


class Settings:
    """Настройки, вычисляемые один раз при импорте."""

    def __init__(self) -> None:
        self.root_dir = ROOT_DIR
        self.app_title = _env("APP_TITLE", "ТехПоддержка AI")
        self.product_name = _env("PRODUCT_NAME", "АРМ «Диспетчер»")
        self.host = _env("HOST", "127.0.0.1")
        self.port = _env_int("PORT", 8000)

        self.data_dir = _env_path("DATA_DIR", ROOT_DIR / "data")
        self.db_path = Path(_env("DB_PATH", str(self.data_dir / "assistant.db")))
        if not self.db_path.is_absolute():
            self.db_path = ROOT_DIR / self.db_path
        self.uploads_dir = self.data_dir / "uploads"
        self.index_dir = self.data_dir / "index"
        self.logs_dir = self.data_dir / "logs"
        self.knowledge_dir = self.data_dir / "knowledge_base"
        self.static_dir = Path(__file__).resolve().parent / "static"

        self.admin_username = _env("ADMIN_USERNAME", "admin")
        self.admin_password = _env("ADMIN_PASSWORD", "admin12345")

        self.chunk_size = max(300, _env_int("CHUNK_SIZE", 1000))
        self.chunk_overlap = max(0, min(_env_int("CHUNK_OVERLAP", 180), self.chunk_size // 2))
        self.top_k = max(1, min(_env_int("TOP_K", 5), 12))
        self.min_score = _env_float("MIN_SCORE", 0.06)
        # Порог подтверждённости ответа найденным контекстом. Если ни один
        # найденный фрагмент не содержит терминов вопроса, вопрос считается
        # выходящим за рамки базы знаний (см. pipeline.grounding_score).
        self.min_grounding = max(0.0, min(1.0, _env_float("MIN_GROUNDING", 0.25)))
        self.contextualize = _env_bool("CONTEXTUALIZE", True)
        self.max_upload_mb = max(1, _env_int("MAX_UPLOAD_MB", 25))
        self.session_days = max(1, _env_int("SESSION_DAYS", 7))

        self.embedding_backend = _env("EMBEDDING_BACKEND", "auto").lower()
        self.local_embedding_dim = max(32, _env_int("LOCAL_EMBEDDING_DIM", 192))
        self.openai_embedding_model = _env(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self.sentence_transformer_model = _env(
            "SENTENCE_TRANSFORMER_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
        )

        self.llm_provider = _env("LLM_PROVIDER", "auto").lower()
        self.llm_temperature = _env_float("LLM_TEMPERATURE", 0.2)
        self.llm_max_tokens = max(128, _env_int("LLM_MAX_TOKENS", 1200))
        self.llm_timeout = max(5, _env_int("LLM_TIMEOUT", 60))

        self.openai_api_key = _env("OPENAI_API_KEY")
        self.openai_base_url = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.openai_model = _env("OPENAI_MODEL", "gpt-4o-mini")

        self.yandex_api_key = _env("YANDEX_API_KEY")
        self.yandex_folder_id = _env("YANDEX_FOLDER_ID")
        self.yandex_model = _env("YANDEX_MODEL", "yandexgpt-lite")
        self.yandex_base_url = _env(
            "YANDEX_BASE_URL", "https://llm.api.cloud.yandex.net/foundationModels/v1"
        )

        self.gigachat_client_id = _env("GIGACHAT_CLIENT_ID")
        self.gigachat_client_secret = _env("GIGACHAT_CLIENT_SECRET")
        self.gigachat_access_token = _env("GIGACHAT_ACCESS_TOKEN")
        self.gigachat_model = _env("GIGACHAT_MODEL", "GigaChat")
        self.gigachat_scope = _env("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        self.gigachat_verify_ssl = _env_bool("GIGACHAT_VERIFY_SSL", False)

        self.ollama_base_url = _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = _env("OLLAMA_MODEL", "llama3.1:8b")

    # ------------------------------------------------------------------
    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.index_dir,
            self.logs_dir,
            self.knowledge_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
settings.ensure_dirs()
