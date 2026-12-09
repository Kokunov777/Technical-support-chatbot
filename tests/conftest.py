"""Общие фикстуры тестов.

Переменные окружения выставляются ДО импорта ``app``, поэтому приложение
использует временный каталог данных и не трогает рабочую базу ``data/``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

TEST_ROOT = Path(tempfile.mkdtemp(prefix="rgr_tests_"))
os.environ["DATA_DIR"] = str(TEST_ROOT)
os.environ["DB_PATH"] = str(TEST_ROOT / "test.db")
os.environ["EMBEDDING_BACKEND"] = "local"
os.environ["LOCAL_EMBEDDING_DIM"] = "96"
os.environ["CHUNK_SIZE"] = "600"
os.environ["CHUNK_OVERLAP"] = "80"
os.environ["LLM_PROVIDER"] = "extractive"
os.environ["MIN_GROUNDING"] = "0.25"
os.environ["ADMIN_USERNAME"] = "admin"
os.environ["ADMIN_PASSWORD"] = "admin12345"
os.environ["CONTEXTUALIZE"] = "true"

import pytest  # noqa: E402

# Небольшая детерминированная база знаний для тестов.
_TEST_DOCS = {
    "01_user_guide.md": (
        "# Руководство пользователя\n\n"
        "## Сброс пароля\n"
        "Чтобы сбросить пароль пользователя, откройте раздел «Администрирование» "
        "и нажмите «Сбросить пароль». После сброса пользователь получит временный "
        "пароль на email.\n\n"
        "## Уведомления\n"
        "Уведомления на email настраиваются в разделе «Настройки → Уведомления». "
        "Проверьте адрес SMTP-сервера и папку «Спам».\n"
    ),
    "02_install.md": (
        "# Установка и обновление\n\n"
        "## Системные требования\n"
        "Windows Server 2019 или новее, 8 ГБ оперативной памяти, 20 ГБ диска.\n\n"
        "## Обновление\n"
        "Для обновления скачайте новый дистрибутив, остановите службу и запустите "
        "установщик. Перед обновлением сделайте резервную копию базы данных.\n"
    ),
    "03_faq.md": (
        "# Частые проблемы\n\n"
        "## Ошибка ERR-101\n"
        "Ошибка ERR-101 означает отсутствие соединения с сервером. Проверьте "
        "сетевой кабель, VPN и перезапустите службу «Диспетчер».\n"
    ),
}


@pytest.fixture(scope="session")
def client():
    """TestClient с запущенным lifespan и заполненной тестовой базой знаний."""
    from fastapi.testclient import TestClient

    from app.config import settings
    from app.main import app

    settings.knowledge_dir.mkdir(parents=True, exist_ok=True)
    for name, text in _TEST_DOCS.items():
        (settings.knowledge_dir / name).write_text(text, encoding="utf-8")

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _fresh_cookies(client):
    """Каждый тест начинает без авторизации."""
    client.cookies.clear()
    yield
    client.cookies.clear()
