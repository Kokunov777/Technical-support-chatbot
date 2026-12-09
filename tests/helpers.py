"""Вспомогательные функции для тестов: генерация файлов и авторизация."""

from __future__ import annotations

import uuid
from pathlib import Path

USER_PASSWORD = "testpass123"


def unique_username(prefix: str = "user") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def register(client, *, prefix: str = "user") -> dict:
    username = unique_username(prefix)
    response = client.post(
        "/api/auth/register",
        json={"username": username, "password": USER_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return response.json()["user"]


def login(client, username: str, password: str) -> dict:
    client.cookies.clear()
    response = client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200, response.text
    return response.json()["user"]


def login_admin(client) -> dict:
    return login(client, "admin", "admin12345")


def make_pdf(path: Path, text: str) -> Path:
    """Создаёт минимальный PDF с текстовым слоем (латиница, Helvetica)."""
    escaped = (
        text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    )
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET"
    stream_bytes = stream.encode("latin-1")
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Length {len(stream_bytes)} >>\nstream\n"
            f"{stream}\nendstream"
        ),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{index} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref_position = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("latin-1")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode("latin-1")
    path.write_bytes(bytes(output))
    return path


def make_docx(path: Path) -> Path:
    """Создаёт DOCX с заголовками и текстом."""
    from docx import Document

    document = Document()
    document.add_heading("Руководство по резервному копированию", level=1)
    document.add_heading("Настройка расписания", level=2)
    document.add_paragraph(
        "Для настройки резервного копирования откройте раздел «Обслуживание» "
        "и укажите время запуска задания."
    )
    document.add_paragraph(
        "Резервные копии сохраняются в каталог backup и хранятся 30 дней."
    )
    document.save(path)
    return path


def make_txt(path: Path) -> Path:
    path.write_text(
        "# Инструкция по экспорту\n\n"
        "## Экспорт в Excel\n"
        "Чтобы выгрузить заявки в Excel, откройте список заявок и нажмите "
        "«Экспорт». Выберите формат XLSX и период.\n",
        encoding="utf-8",
    )
    return path
