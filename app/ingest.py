"""Индексация документов: загрузка → чанки → запись в БД → пересчёт индекса."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from . import db
from .config import settings
from .rag.chunker import chunk_document
from .rag.index import index
from .rag.loaders import SUPPORTED_EXTENSIONS, DocumentError, load_document

logger = logging.getLogger(__name__)


def process_document(doc_id: str, *, reindex: bool = True) -> dict:
    """Парсит документ, сохраняет чанки и обновляет статус."""
    doc = db.get_document(doc_id)
    if doc is None:
        raise DocumentError("Документ не найден в базе.")
    path = Path(doc["path"])
    try:
        loaded = load_document(path)
        chunks = chunk_document(
            doc_id,
            loaded,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise DocumentError("После разбиения не осталось непустых фрагментов.")
        db.replace_chunks(doc_id, chunks)
        db.update_document(
            doc_id,
            title=loaded.title,
            pages=loaded.pages,
            chunks=len(chunks),
            status="ready",
            error="",
        )
        logger.info(
            "Документ «%s» проиндексирован: страниц=%s, чанков=%s",
            loaded.title,
            loaded.pages,
            len(chunks),
        )
    except Exception as exc:
        logger.exception("Ошибка индексации документа %s: %s", doc["filename"], exc)
        db.update_document(doc_id, status="error", error=str(exc)[:1000])
        if reindex:
            index.refresh(force=True)
        raise
    if reindex:
        index.refresh(force=True)
    return db.get_document(doc_id) or {}


def ingest_file(
    path: str | Path,
    *,
    origin: str,
    uploaded_by: Optional[int],
    filename: Optional[str] = None,
) -> dict:
    """Регистрирует новый файл и запускает индексацию."""
    path = Path(path)
    filename = filename or path.name
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Формат «{ext or 'без расширения'}» не поддерживается. "
            "Допустимы PDF, DOCX, TXT и MD."
        )
    doc = db.create_document(
        filename=filename,
        title=path.stem,
        path=str(path.resolve()),
        ext=ext,
        size=path.stat().st_size if path.exists() else 0,
        origin=origin,
        uploaded_by=uploaded_by,
        status="processing",
    )
    try:
        return process_document(doc["id"], reindex=True)
    except Exception:
        # Документ остаётся в БД со статусом error — администратор увидит причину.
        return db.get_document(doc["id"]) or doc


def _knowledge_files(root: Path) -> list[Path]:
    """Все поддерживаемые файлы базы знаний рекурсивно.

    Служебные и архивные файлы/папки, имя которых начинается с «_» или «.», не
    индексируются: это позволяет хранить рядом README, черновики и архив.
    """
    files: list[Path] = []
    if not root.is_dir():
        return files
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(("_", ".")) for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


def seed_knowledge_base() -> int:
    """Индексирует демонстрационную базу знаний при первом запуске."""
    if db.list_documents():
        return 0
    settings.knowledge_dir.mkdir(parents=True, exist_ok=True)
    files = _knowledge_files(settings.knowledge_dir)
    if not files:
        logger.info("База знаний пуста: добавьте документы через админ-панель.")
        return 0

    count = 0
    for path in files:
        try:
            doc = db.create_document(
                filename=path.name,
                title=path.stem,
                path=str(path.resolve()),
                ext=path.suffix.lower(),
                size=path.stat().st_size,
                origin="seed",
                uploaded_by=None,
                status="processing",
            )
            process_document(doc["id"], reindex=False)
            count += 1
        except Exception as exc:
            logger.exception("Не удалось проиндексировать демо-документ %s: %s", path.name, exc)
    index.refresh(force=True)
    logger.info("Демонстрационная база знаний: проиндексировано %s файлов.", count)
    return count


def reindex_all() -> dict:
    """Переиндексирует все документы (например, после смены эмбеддингов)."""
    docs = db.list_documents()
    ok, failed = 0, 0
    for doc in docs:
        path = Path(doc["path"])
        if not path.is_file():
            db.update_document(
                doc["id"], status="error", error="Файл не найден на диске."
            )
            failed += 1
            continue
        try:
            process_document(doc["id"], reindex=False)
            ok += 1
        except Exception:
            failed += 1
    index.refresh(force=True)
    return {"total": len(docs), "ok": ok, "failed": failed}


def remove_document(doc_id: str) -> bool:
    doc = db.get_document(doc_id)
    if doc is None:
        return False
    db.delete_document(doc_id)
    # Удаляем только загруженные пользователем файлы; демо-документы оставляем.
    if doc.get("origin") == "upload":
        try:
            path = Path(doc["path"]).resolve()
            if path.is_file() and settings.uploads_dir.resolve() in path.parents:
                path.unlink()
        except Exception:
            logger.exception("Не удалось удалить файл %s", doc.get("path"))
    index.refresh(force=True)
    return True
