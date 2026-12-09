"""Слой данных: SQLite.

Одна база хранит пользователей, сессии, чаты, сообщения, документы,
чанки (с векторами эмбеддингов) и журнал запросов. SQLite выбран как
встраиваемое хранилище, не требующее отдельного сервера; векторный поиск
выполняется по BLOB-полю ``chunks.embedding``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

from .config import settings
from .security import hash_password, verify_password

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token      TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);

CREATE TABLE IF NOT EXISTS chats (
    id         TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    citations  TEXT NOT NULL DEFAULT '[]',
    provider   TEXT,
    latency_ms REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);

CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    title       TEXT NOT NULL,
    path        TEXT NOT NULL,
    ext         TEXT NOT NULL,
    size        INTEGER NOT NULL DEFAULT 0,
    pages       INTEGER NOT NULL DEFAULT 0,
    chunks      INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'ready'
                CHECK (status IN ('ready', 'processing', 'error')),
    error       TEXT,
    origin      TEXT NOT NULL DEFAULT 'upload'
                CHECK (origin IN ('upload', 'seed')),
    uploaded_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    metadata    TEXT NOT NULL DEFAULT '{}',
    embedding   BLOB,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS query_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER REFERENCES users(id) ON DELETE SET NULL,
    chat_id     TEXT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    provider    TEXT,
    use_rag     INTEGER NOT NULL DEFAULT 1,
    retrieved   TEXT NOT NULL DEFAULT '[]',
    latency_ms  REAL,
    feedback    INTEGER,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_created ON query_logs(created_at DESC);

CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_db():
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    settings.ensure_dirs()
    with get_db() as conn:
        conn.executescript(SCHEMA)
        row = conn.execute(
            "SELECT id FROM users WHERE username = ? COLLATE NOCASE",
            (settings.admin_username,),
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) "
                "VALUES (?, ?, 'admin', ?)",
                (settings.admin_username, hash_password(settings.admin_password), utcnow()),
            )


# ---------------------------------------------------------------------------
# Пользователи и сессии
# ---------------------------------------------------------------------------
def create_user(username: str, password: str, role: str = "user") -> dict[str, Any]:
    username = username.strip()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, hash_password(password), role, utcnow()),
        )
        return {
            "id": cur.lastrowid,
            "username": username,
            "role": role,
            "created_at": utcnow(),
        }


def get_user_by_username(username: str) -> Optional[sqlite3.Row]:
    with get_db() as conn:
        return conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username.strip(),)
        ).fetchone()


def authenticate(username: str, password: str) -> Optional[dict[str, Any]]:
    row = get_user_by_username(username)
    if row is None or not verify_password(password, row["password_hash"]):
        return None
    return _public_user(row)


def _public_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def get_user(user_id: int) -> Optional[dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _public_user(row) if row else None


def create_session(user_id: int, days: Optional[int] = None) -> str:
    from .security import new_session_token

    token = new_session_token()
    expires = datetime.now(timezone.utc) + timedelta(days=days or settings.session_days)
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token, user_id, utcnow(), expires.isoformat(timespec="seconds")),
        )
    return token


def user_by_session(token: Optional[str]) -> Optional[dict[str, Any]]:
    if not token:
        return None
    with get_db() as conn:
        row = conn.execute(
            "SELECT u.*, s.expires_at FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token = ?",
            (token,),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] < utcnow():
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return None
        return _public_user(row)


def delete_session(token: Optional[str]) -> None:
    if not token:
        return
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def cleanup_sessions() -> None:
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (utcnow(),))


# ---------------------------------------------------------------------------
# Чаты и сообщения
# ---------------------------------------------------------------------------
def create_chat(user_id: int, title: str = "Новый диалог") -> dict[str, Any]:
    chat_id = uuid.uuid4().hex
    now = utcnow()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO chats (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, user_id, title, now, now),
        )
    return {"id": chat_id, "title": title, "created_at": now, "updated_at": now}


def list_chats(user_id: int) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count "
            "FROM chats c WHERE c.user_id = ? ORDER BY c.updated_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_chat(chat_id: str, user_id: int) -> Optional[dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)
        ).fetchone()
        return dict(row) if row else None


def rename_chat(chat_id: str, user_id: int, title: str) -> bool:
    with get_db() as conn:
        cur = conn.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (title[:120], utcnow(), chat_id, user_id),
        )
        return cur.rowcount > 0


def touch_chat(chat_id: str, title: Optional[str] = None) -> None:
    with get_db() as conn:
        if title:
            conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (title[:120], utcnow(), chat_id),
            )
        else:
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (utcnow(), chat_id))


def delete_chat(chat_id: str, user_id: int) -> bool:
    with get_db() as conn:
        cur = conn.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id))
        return cur.rowcount > 0


def add_message(
    chat_id: str,
    role: str,
    content: str,
    *,
    citations: Optional[list[dict[str, Any]]] = None,
    provider: Optional[str] = None,
    latency_ms: Optional[float] = None,
) -> dict[str, Any]:
    now = utcnow()
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO messages (chat_id, role, content, citations, provider, latency_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chat_id,
                role,
                content,
                json.dumps(citations or [], ensure_ascii=False),
                provider,
                latency_ms,
                now,
            ),
        )
        return {
            "id": cur.lastrowid,
            "chat_id": chat_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "provider": provider,
            "latency_ms": latency_ms,
            "created_at": now,
        }


def list_messages(chat_id: str, user_id: int, limit: int = 200) -> list[dict[str, Any]]:
    if get_chat(chat_id, user_id) is None:
        return []
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id ASC LIMIT ?",
            (chat_id, limit),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["citations"] = json.loads(item["citations"] or "[]")
        except json.JSONDecodeError:
            item["citations"] = []
        result.append(item)
    return result


def recent_history(chat_id: str, limit: int = 6) -> list[dict[str, str]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
            (chat_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def get_message(message_id: int) -> Optional[dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Документы и чанки
# ---------------------------------------------------------------------------
def create_document(
    *,
    filename: str,
    title: str,
    path: str,
    ext: str,
    size: int,
    origin: str,
    uploaded_by: Optional[int],
    status: str = "processing",
) -> dict[str, Any]:
    doc_id = uuid.uuid4().hex
    with get_db() as conn:
        conn.execute(
            "INSERT INTO documents "
            "(id, filename, title, path, ext, size, pages, chunks, status, error, origin, uploaded_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, NULL, ?, ?, ?)",
            (doc_id, filename, title, path, ext, size, status, origin, uploaded_by, utcnow()),
        )
    return {
        "id": doc_id,
        "filename": filename,
        "title": title,
        "path": path,
        "ext": ext,
        "size": size,
        "status": status,
        "origin": origin,
    }


def update_document(
    doc_id: str,
    *,
    title: Optional[str] = None,
    pages: Optional[int] = None,
    chunks: Optional[int] = None,
    status: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    for name, value in (
        ("title", title),
        ("pages", pages),
        ("chunks", chunks),
        ("status", status),
        ("error", error),
    ):
        if value is not None:
            fields.append(f"{name} = ?")
            values.append(value)
    if not fields:
        return
    values.append(doc_id)
    with get_db() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", values)


def list_documents() -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT d.*, u.username AS uploaded_by_name FROM documents d "
            "LEFT JOIN users u ON u.id = d.uploaded_by ORDER BY d.created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def get_document(doc_id: str) -> Optional[dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT d.*, u.username AS uploaded_by_name FROM documents d "
            "LEFT JOIN users u ON u.id = d.uploaded_by WHERE d.id = ?",
            (doc_id,),
        ).fetchone()
        return dict(row) if row else None


def find_document_by_filename(filename: str) -> Optional[dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE filename = ? ORDER BY created_at DESC LIMIT 1",
            (filename,),
        ).fetchone()
        return dict(row) if row else None


def delete_document(doc_id: str) -> Optional[dict[str, Any]]:
    doc = get_document(doc_id)
    if doc is None:
        return None
    with get_db() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return doc


def replace_chunks(
    doc_id: str,
    chunks: Iterable[dict[str, Any]],
    *,
    embeddings: Optional[list[bytes]] = None,
) -> int:
    """Полностью заменить чанки документа. Возвращает количество."""
    now = utcnow()
    rows = list(chunks)
    with get_db() as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        for index, chunk in enumerate(rows):
            blob = embeddings[index] if embeddings and index < len(embeddings) else None
            conn.execute(
                "INSERT INTO chunks (id, doc_id, chunk_index, content, metadata, embedding, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    chunk["id"],
                    doc_id,
                    chunk.get("chunk_index", index),
                    chunk["content"],
                    json.dumps(chunk.get("metadata", {}), ensure_ascii=False),
                    blob,
                    now,
                ),
            )
    return len(rows)


def list_chunks_for_index() -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT c.id, c.doc_id, c.chunk_index, c.content, c.metadata, "
            "d.title, d.filename, d.ext, d.path "
            "FROM chunks c JOIN documents d ON d.id = c.doc_id "
            "WHERE d.status = 'ready' ORDER BY d.created_at, c.chunk_index"
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item["metadata"] or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        result.append(item)
    return result


def chunk_count() -> int:
    with get_db() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


def update_chunk_embeddings(items: list[tuple[str, bytes]]) -> None:
    """items: [(chunk_id, blob), ...] (порядок: embedding, id)."""
    with get_db() as conn:
        conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?", items)


def list_chunk_embeddings(chunk_ids: list[str]) -> dict[str, bytes]:
    if not chunk_ids:
        return {}
    result: dict[str, bytes] = {}
    with get_db() as conn:
        # SQLite имеет ограничение на число параметров — идём порциями.
        for start in range(0, len(chunk_ids), 800):
            batch = chunk_ids[start : start + 800]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT id, embedding FROM chunks WHERE id IN ({placeholders})",
                batch,
            ).fetchall()
            for row in rows:
                if row["embedding"] is not None:
                    result[row["id"]] = row["embedding"]
    return result


# ---------------------------------------------------------------------------
# Журнал запросов
# ---------------------------------------------------------------------------
def log_query(
    *,
    user_id: Optional[int],
    chat_id: Optional[str],
    question: str,
    answer: str,
    provider: str,
    use_rag: bool,
    retrieved: list[dict[str, Any]],
    latency_ms: float,
) -> int:
    with get_db() as conn:
        cur = conn.execute(
            "INSERT INTO query_logs "
            "(user_id, chat_id, question, answer, provider, use_rag, retrieved, latency_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                chat_id,
                question,
                answer,
                provider,
                1 if use_rag else 0,
                json.dumps(retrieved, ensure_ascii=False),
                latency_ms,
                utcnow(),
            ),
        )
        return int(cur.lastrowid)


def set_feedback(log_id: int, value: Optional[int], user_id: int) -> bool:
    # Разрешаем ставить оценку только на свои запросы.
    with get_db() as conn:
        cur = conn.execute(
            "UPDATE query_logs SET feedback = ? WHERE id = ? AND user_id = ?",
            (value, log_id, user_id),
        )
        return cur.rowcount > 0


def list_logs(limit: int = 100) -> list[dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT l.*, u.username FROM query_logs l "
            "LEFT JOIN users u ON u.id = l.user_id ORDER BY l.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["retrieved"] = json.loads(item["retrieved"] or "[]")
        except json.JSONDecodeError:
            item["retrieved"] = []
        result.append(item)
    return result


def stats() -> dict[str, Any]:
    with get_db() as conn:
        one = lambda sql, params=(): conn.execute(sql, params).fetchone()[0]  # noqa: E731
        documents = one("SELECT COUNT(*) FROM documents")
        chunks = one("SELECT COUNT(*) FROM chunks")
        users = one("SELECT COUNT(*) FROM users")
        messages = one("SELECT COUNT(*) FROM messages")
        queries = one("SELECT COUNT(*) FROM query_logs")
        good = one("SELECT COUNT(*) FROM query_logs WHERE feedback = 1")
        bad = one("SELECT COUNT(*) FROM query_logs WHERE feedback = -1")
        avg_latency = one("SELECT COALESCE(AVG(latency_ms), 0) FROM query_logs")
        providers = [
            dict(row)
            for row in conn.execute(
                "SELECT COALESCE(provider, '—') AS provider, COUNT(*) AS count "
                "FROM query_logs GROUP BY provider ORDER BY count DESC"
            ).fetchall()
        ]
    return {
        "documents": documents,
        "chunks": chunks,
        "users": users,
        "messages": messages,
        "queries": queries,
        "feedback_good": good,
        "feedback_bad": bad,
        "avg_latency_ms": round(float(avg_latency or 0), 1),
        "providers": providers,
    }


# ---------------------------------------------------------------------------
# Служебные метаданные индекса
# ---------------------------------------------------------------------------
def get_meta(key: str) -> Optional[str]:
    with get_db() as conn:
        row = conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None


def set_meta(key: str, value: str) -> None:
    with get_db() as conn:
        conn.execute(
            "INSERT INTO index_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
