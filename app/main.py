"""FastAPI-приложение чат-бота технической поддержки (RAG)."""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

from . import db
from .config import settings
from .ingest import ingest_file, reindex_all, remove_document, seed_knowledge_base
from .rag.index import index
from .rag.loaders import SUPPORTED_EXTENSIONS
from .rag.pipeline import pipeline
from .schemas import (
    ChatCreateRequest,
    ChatMessageRequest,
    ChatRenameRequest,
    CompareRequest,
    FeedbackRequest,
    LoginRequest,
    RegisterRequest,
)
from .security import validate_credentials

COOKIE_NAME = "sid"
logger = logging.getLogger("app")


# ---------------------------------------------------------------------------
# Логирование и жизненный цикл
# ---------------------------------------------------------------------------
def setup_logging() -> None:
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if not any(getattr(h, "_assistant_file", False) for h in root.handlers):
        file_handler = RotatingFileHandler(
            settings.logs_dir / "assistant.log",
            maxBytes=2_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        file_handler._assistant_file = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)
        if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
            stream = logging.StreamHandler()
            stream.setFormatter(
                logging.Formatter("%(levelname)s | %(name)s | %(message)s")
            )
            root.addHandler(stream)
        root.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    db.init_db()
    db.cleanup_sessions()
    logger.info("Запуск %s. База данных: %s", settings.app_title, settings.db_path)
    seeded = await run_in_threadpool(seed_knowledge_base)
    if seeded:
        logger.info("Добавлено демонстрационных документов: %s", seeded)
    await run_in_threadpool(index.refresh)
    info = pipeline.info()
    logger.info(
        "LLM: %s | эмбеддинги: %s | чанков: %s",
        info["llm"].get("label"),
        info["index"].get("backend"),
        info["index"].get("chunks"),
    )
    yield
    logger.info("Остановка приложения.")


app = FastAPI(
    title=settings.app_title,
    description=(
        "RAG-ассистент технической поддержки: загрузка документации, "
        "семантический поиск и генерация ответов."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; script-src 'self'; "
            "connect-src 'self'; font-src 'self'; frame-ancestors 'none'",
        )
        return response


app.add_middleware(SecurityHeadersMiddleware)
app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


# ---------------------------------------------------------------------------
# Зависимости
# ---------------------------------------------------------------------------
def current_user(request: Request) -> dict:
    user = db.user_by_session(request.cookies.get(COOKIE_NAME))
    if user is None:
        raise HTTPException(status_code=401, detail="Требуется авторизация")
    return user


def optional_user(request: Request) -> Optional[dict]:
    return db.user_by_session(request.cookies.get(COOKIE_NAME))


def admin_user(user: dict = Depends(current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Нужны права администратора")
    return user


def _set_session(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=settings.session_days * 86_400,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
    )


def _clear_session(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/")


def _public_document(doc: dict) -> dict:
    return {
        key: doc.get(key)
        for key in (
            "id",
            "filename",
            "title",
            "ext",
            "size",
            "pages",
            "chunks",
            "status",
            "error",
            "origin",
            "uploaded_by_name",
            "created_at",
        )
    }


def _safe_filename(name: str) -> str:
    name = Path(name or "document").name
    name = re.sub(r"[^\w.\-А-Яа-яЁё ]+", "_", name, flags=re.UNICODE).strip(" ._")
    if not name:
        name = "document.txt"
    if len(name) > 120:
        stem, suffix = Path(name).stem[:100], Path(name).suffix
        name = stem + suffix
    return name


# ---------------------------------------------------------------------------
# Аутентификация
# ---------------------------------------------------------------------------
@app.post("/api/auth/register")
def register(payload: RegisterRequest, response: Response):
    error = validate_credentials(payload.username, payload.password)
    if error:
        raise HTTPException(status_code=400, detail=error)
    try:
        user = db.create_user(payload.username.strip(), payload.password, role="user")
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Пользователь с таким логином уже существует")
    token = db.create_session(user["id"])
    _set_session(response, token)
    logger.info("Регистрация пользователя %s", user["username"])
    return {"user": user}


@app.post("/api/auth/login")
def login(payload: LoginRequest, response: Response):
    user = db.authenticate(payload.username, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")
    token = db.create_session(user["id"])
    _set_session(response, token)
    logger.info("Вход пользователя %s", user["username"])
    return {"user": user}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    db.delete_session(request.cookies.get(COOKIE_NAME))
    _clear_session(response)
    return {"ok": True}


@app.get("/api/auth/me")
def me(user: Optional[dict] = Depends(optional_user)):
    return {"user": user}


# ---------------------------------------------------------------------------
# Служебные endpoints
# ---------------------------------------------------------------------------
@app.get("/api/config")
def config():
    info = pipeline.info()
    return {
        "app_title": settings.app_title,
        "product_name": settings.product_name,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_mb": settings.max_upload_mb,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "min_grounding": settings.min_grounding,
        "llm": info["llm"],
        "index": info["index"],
        "generative": bool(info["llm"].get("generative")),
    }


@app.get("/api/health")
def health():
    try:
        with db.get_db() as conn:
            conn.execute("SELECT 1").fetchone()
        database = "ok"
    except Exception as exc:
        database = f"error: {exc}"
    return {
        "status": "ok" if database == "ok" else "degraded",
        "database": database,
        "documents": len(db.list_documents()),
        "chunks": db.chunk_count(),
        "index": index.info(),
        "llm": pipeline.info()["llm"],
    }


@app.get("/api/stats")
def stats(user: dict = Depends(current_user)):
    return {
        "stats": db.stats(),
        "index": index.info(),
        "llm": pipeline.info()["llm"],
    }


# ---------------------------------------------------------------------------
# Чаты
# ---------------------------------------------------------------------------
@app.get("/api/chats")
def get_chats(user: dict = Depends(current_user)):
    return {"chats": db.list_chats(user["id"])}


@app.post("/api/chats")
def create_chat(payload: ChatCreateRequest, user: dict = Depends(current_user)):
    title = (payload.title or "Новый диалог").strip() or "Новый диалог"
    return {"chat": db.create_chat(user["id"], title[:120])}


@app.patch("/api/chats/{chat_id}")
def rename_chat(chat_id: str, payload: ChatRenameRequest, user: dict = Depends(current_user)):
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Название не может быть пустым")
    if not db.rename_chat(chat_id, user["id"], title):
        raise HTTPException(status_code=404, detail="Диалог не найден")
    return {"ok": True, "title": title[:120]}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, user: dict = Depends(current_user)):
    if not db.delete_chat(chat_id, user["id"]):
        raise HTTPException(status_code=404, detail="Диалог не найден")
    return {"ok": True}


@app.get("/api/chats/{chat_id}/messages")
def get_messages(chat_id: str, user: dict = Depends(current_user)):
    if db.get_chat(chat_id, user["id"]) is None:
        raise HTTPException(status_code=404, detail="Диалог не найден")
    return {"messages": db.list_messages(chat_id, user["id"])}


@app.post("/api/chats/{chat_id}/messages")
def send_message(
    chat_id: str,
    payload: ChatMessageRequest,
    user: dict = Depends(current_user),
):
    chat = db.get_chat(chat_id, user["id"])
    if chat is None:
        raise HTTPException(status_code=404, detail="Диалог не найден")
    question = payload.content.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Вопрос не может быть пустым")

    history = db.recent_history(chat_id, limit=6)
    user_message = db.add_message(chat_id, "user", question)

    try:
        answer = pipeline.answer(
            question,
            history=history,
            use_rag=payload.use_rag,
            top_k=payload.top_k,
        )
    except Exception as exc:
        logger.exception("Ошибка RAG-пайплайна: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Не удалось сформировать ответ. Попробуйте ещё раз.",
        )

    assistant_message = db.add_message(
        chat_id,
        "assistant",
        answer.text,
        citations=answer.citations,
        provider=answer.provider,
        latency_ms=round(answer.latency_ms, 1),
    )

    if not history:
        title = " ".join(question.split())[:70]
        if len(title) > 67:
            title = title[:67].rstrip() + "…"
        db.rename_chat(chat_id, user["id"], title)
    else:
        db.touch_chat(chat_id)

    log_id = db.log_query(
        user_id=user["id"],
        chat_id=chat_id,
        question=question,
        answer=answer.text,
        provider=answer.provider,
        use_rag=answer.use_rag,
        retrieved=answer.retrieved,
        latency_ms=round(answer.latency_ms, 1),
    )
    logger.info(
        "Q&A user=%s chat=%s rag=%s provider=%s chunks=%s latency=%.0fms",
        user["username"],
        chat_id[:8],
        answer.use_rag,
        answer.provider,
        len(answer.citations),
        answer.latency_ms,
    )

    return {
        "user_message": user_message,
        "assistant_message": assistant_message,
        "meta": {
            "provider": answer.provider,
            "provider_label": answer.provider_label,
            "generative": answer.generative,
            "use_rag": answer.use_rag,
            "latency_ms": round(answer.latency_ms, 1),
            "query": answer.query,
            "grounding": answer.grounding,
            "log_id": log_id,
            "error": answer.error,
        },
    }


@app.post("/api/compare")
def compare(payload: CompareRequest, user: dict = Depends(current_user)):
    """Сравнение ответов с RAG и без RAG (для отчёта/исследования)."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Вопрос не может быть пустым")
    with_rag = pipeline.answer(question, use_rag=True, top_k=payload.top_k)
    without_rag = pipeline.answer(question, use_rag=False, top_k=payload.top_k)
    return {
        "question": question,
        "rag": {
            "answer": with_rag.text,
            "citations": with_rag.citations,
            "provider": with_rag.provider,
            "provider_label": with_rag.provider_label,
            "latency_ms": round(with_rag.latency_ms, 1),
            "grounding": with_rag.grounding,
        },
        "no_rag": {
            "answer": without_rag.text,
            "citations": without_rag.citations,
            "provider": without_rag.provider,
            "provider_label": without_rag.provider_label,
            "latency_ms": round(without_rag.latency_ms, 1),
        },
    }


@app.post("/api/feedback/{log_id}")
def feedback(log_id: int, payload: FeedbackRequest, user: dict = Depends(current_user)):
    if not db.set_feedback(log_id, payload.value, user["id"]):
        raise HTTPException(status_code=404, detail="Запись не найдена")
    return {"ok": True}


# ---------------------------------------------------------------------------
# Документы
# ---------------------------------------------------------------------------
@app.get("/api/documents")
def documents(user: dict = Depends(current_user)):
    return {
        "documents": [_public_document(doc) for doc in db.list_documents()],
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_mb": settings.max_upload_mb,
    }


@app.post("/api/documents")
async def upload_document(
    file: UploadFile = File(...),
    user: dict = Depends(admin_user),
):
    filename = _safe_filename(file.filename or "document")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Формат «{ext or 'без расширения'}» не поддерживается. "
                "Загрузите PDF, DOCX, TXT или MD."
            ),
        )

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    destination = settings.uploads_dir / stored_name
    size = 0
    try:
        with destination.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Файл больше {settings.max_upload_mb} МБ.",
                    )
                handle.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        logger.exception("Ошибка сохранения файла: %s", exc)
        raise HTTPException(status_code=500, detail="Не удалось сохранить файл.")
    finally:
        await file.close()

    if size == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Файл пуст.")

    doc = await run_in_threadpool(
        ingest_file,
        destination,
        origin="upload",
        uploaded_by=user["id"],
        filename=filename,
    )
    if doc.get("status") == "error":
        raise HTTPException(
            status_code=400,
            detail={
                "message": doc.get("error") or "Не удалось проиндексировать документ.",
                "document": _public_document(doc),
            },
        )
    logger.info(
        "Загружен документ %s (%s, чанков=%s) пользователем %s",
        filename,
        doc.get("ext"),
        doc.get("chunks"),
        user["username"],
    )
    return {"document": _public_document(doc)}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, user: dict = Depends(admin_user)):
    if not remove_document(doc_id):
        raise HTTPException(status_code=404, detail="Документ не найден")
    logger.info("Документ %s удалён пользователем %s", doc_id, user["username"])
    return {"ok": True}


@app.post("/api/documents/reindex")
def reindex(user: dict = Depends(admin_user)):
    result = reindex_all()
    logger.info("Переиндексация: %s", result)
    return result


# ---------------------------------------------------------------------------
# Админ-панель
# ---------------------------------------------------------------------------
@app.get("/api/admin/logs")
def admin_logs(
    limit: int = Query(default=100, ge=1, le=500),
    user: dict = Depends(admin_user),
):
    return {"logs": db.list_logs(limit)}


@app.get("/api/admin/stats")
def admin_stats(user: dict = Depends(admin_user)):
    return {
        "stats": db.stats(),
        "index": index.info(),
        "llm": pipeline.info()["llm"],
        "config": {
            "embedding_backend": settings.embedding_backend,
            "llm_provider": settings.llm_provider,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "min_grounding": settings.min_grounding,
        },
    }


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return FileResponse(settings.static_dir / "index.html")


@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    path = settings.static_dir / "favicon.svg"
    if path.is_file():
        return FileResponse(path, media_type="image/svg+xml")
    return Response(status_code=204)


@app.exception_handler(404)
async def not_found(request: Request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Не найдено"}, status_code=404)
    return FileResponse(settings.static_dir / "index.html")
