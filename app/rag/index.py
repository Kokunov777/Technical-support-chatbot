"""Векторный индекс и семантический поиск.

Векторы хранятся в SQLite (``chunks.embedding``) и кэшируются в памяти.
Поиск — косинусная близость + лексическая составляющая (гибридный поиск).
Для локального backend модель TF-IDF/LSA сохраняется в ``data/index``,
поэтому повторный запуск не требует переиндексации.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from .. import db
from ..config import settings
from .embeddings import (
    EmbeddingBackend,
    EmbeddingError,
    LocalLsaEmbedding,
    create_embedding_backend,
)
from .text_utils import shorten, token_overlap, tokenize

logger = logging.getLogger(__name__)


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    doc_title: str
    filename: str
    content: str
    section: Optional[str]
    page: Optional[int]
    semantic: float
    lexical: float
    score: float

    def to_citation(self, index: int) -> dict:
        return {
            "index": index,
            "chunk_id": self.chunk_id,
            "document_id": self.doc_id,
            "document_title": self.doc_title,
            "filename": self.filename,
            "section": self.section,
            "page": self.page,
            "score": round(self.score, 3),
            "semantic": round(self.semantic, 3),
            "lexical": round(self.lexical, 3),
            "excerpt": shorten(self.content, 420),
        }

    def to_log(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.doc_id,
            "filename": self.filename,
            "score": round(self.score, 3),
        }


def _row_embedding_text(row: dict) -> str:
    metadata = row.get("metadata") or {}
    tags = metadata.get("tags") or []
    tags_text = " ".join(str(tag) for tag in tags) if isinstance(tags, list) else str(tags)
    parts = [
        str(row.get("title") or ""),
        str(metadata.get("section") or ""),
        str(metadata.get("type") or ""),
        str(metadata.get("level") or ""),
        tags_text,
        row.get("content") or "",
    ]
    return "\n".join(part for part in parts if part).strip()


def _fingerprint(rows: list[dict], signature: str) -> str:
    digest = hashlib.sha256()
    digest.update(signature.encode("utf-8"))
    for row in rows:
        digest.update(str(row["id"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(row.get("title") or "").encode("utf-8"))
        digest.update(b"\0")
        digest.update((row.get("content") or "").encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class RetrievalIndex:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.backend: Optional[EmbeddingBackend] = None
        self.rows: list[dict] = []
        self.vectors: Optional[np.ndarray] = None
        self.fingerprint = ""
        self.loaded = False
        self.last_error: Optional[str] = None
        self.updated_at: Optional[str] = None
        # Название продукта присутствует почти в каждом заголовке, поэтому
        # само по себе оно не должно «притягивать» любой документ.
        self._generic_field_tokens = set(tokenize(settings.product_name)) | {"программ"}

    # ------------------------------------------------------------------
    @property
    def model_path(self) -> Path:
        return settings.index_dir / "local_embedding.joblib"

    @property
    def meta_path(self) -> Path:
        return settings.index_dir / "index_meta.json"

    def _read_meta(self) -> dict:
        try:
            return json.loads(self.meta_path.read_text("utf-8"))
        except Exception:
            return {}

    def _write_meta(self, payload: dict) -> None:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        tmp.replace(self.meta_path)

    # ------------------------------------------------------------------
    def refresh(self, *, force: bool = False) -> None:
        """Перечитать чанки из БД и при необходимости пересчитать векторы."""
        with self._lock:
            rows = db.list_chunks_for_index()
            if self.backend is None:
                self.backend = create_embedding_backend()
            assert self.backend is not None
            signature = self.backend.signature
            fingerprint = _fingerprint(rows, signature)

            if not rows:
                self.rows = []
                self.vectors = np.zeros((0, 1), dtype=np.float32)
                self.fingerprint = fingerprint
                self.loaded = True
                self.last_error = None
                self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self._write_meta(
                    {
                        "fingerprint": fingerprint,
                        "backend": signature,
                        "chunks": 0,
                        "updated_at": self.updated_at,
                    }
                )
                logger.info("Индекс пуст: в базе знаний нет чанков.")
                return

            if (
                not force
                and self.loaded
                and self.fingerprint == fingerprint
                and self.vectors is not None
                and len(self.vectors) == len(rows)
            ):
                self.rows = rows
                return

            meta = self._read_meta()
            cache_valid = (
                not force
                and meta.get("fingerprint") == fingerprint
                and meta.get("backend") == signature
                and int(meta.get("chunks", -1)) == len(rows)
            )

            try:
                self._build(rows, cache_valid=cache_valid)
            except Exception as exc:
                logger.exception("Ошибка построения индекса: %s", exc)
                self.last_error = str(exc)
                if self.backend.name != "local":
                    logger.warning("Переключаюсь на локальные эмбеддинги после ошибки.")
                    self.backend = LocalLsaEmbedding(settings.local_embedding_dim)
                    signature = self.backend.signature
                    fingerprint = _fingerprint(rows, signature)
                    self._build(rows, cache_valid=False)
                else:
                    raise

            self.rows = rows
            self.fingerprint = fingerprint
            self.loaded = True
            self.last_error = None
            self.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._write_meta(
                {
                    "fingerprint": fingerprint,
                    "backend": signature,
                    "chunks": len(rows),
                    "dim": int(self.vectors.shape[1]) if self.vectors is not None else 0,
                    "updated_at": self.updated_at,
                }
            )

    def _build(self, rows: list[dict], *, cache_valid: bool) -> None:
        assert self.backend is not None
        texts = [_row_embedding_text(row) for row in rows]

        if self.backend.name == "local":
            local = self.backend
            assert isinstance(local, LocalLsaEmbedding)
            if cache_valid and local.load(self.model_path):
                if local.vectors is None or len(local.vectors) != len(rows):
                    raise EmbeddingError("Кэш эмбеддингов не соответствует документам.")
                self.vectors = local.vectors.astype(np.float32)
                logger.info("Локальный индекс загружен из кэша (%s чанков).", len(rows))
                return
            local.fit(texts)
            assert local.vectors is not None
            self.vectors = local.vectors
            local.save(self.model_path)
            logger.info("Локальный индекс пересчитан (%s чанков).", len(rows))
            return

        # Нейросетевые эмбеддинги: пробуем взять готовые векторы из SQLite.
        if cache_valid:
            stored = db.list_chunk_embeddings([row["id"] for row in rows])
            if len(stored) == len(rows):
                try:
                    vectors = np.vstack(
                        [
                            np.frombuffer(stored[row["id"]], dtype=np.float32)
                            for row in rows
                        ]
                    )
                    if vectors.shape[1] > 0:
                        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                        self.vectors = (vectors / np.maximum(norms, 1e-12)).astype(
                            np.float32
                        )
                        logger.info(
                            "Векторы загружены из SQLite (%s чанков).", len(rows)
                        )
                        return
                except Exception:
                    logger.exception("Не удалось прочитать embeddings из SQLite")

        vectors = self.backend.embed_documents(texts)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
        self.vectors = vectors
        try:
            db.update_chunk_embeddings(
                [(row["id"], vectors[i].tobytes()) for i, row in enumerate(rows)]
            )
        except Exception:
            logger.exception("Не удалось сохранить embeddings в SQLite")
        logger.info(
            "Нейросетевые эмбеддинги рассчитаны (%s чанков, %s измерений).",
            len(rows),
            vectors.shape[1],
        )

    # ------------------------------------------------------------------
    def ensure_ready(self) -> None:
        with self._lock:
            if not self.loaded:
                self.refresh()

    def _field_overlap(self, row: dict, query_tokens: set[str]) -> float:
        """Совпадение запроса с названием, разделом и тегами чанка."""
        if not query_tokens:
            return 0.0
        meaningful = query_tokens - self._generic_field_tokens
        if not meaningful:
            meaningful = query_tokens
        metadata = row.get("metadata") or {}
        title_tokens = set(tokenize(str(row.get("title") or "")))
        section_tokens = set(tokenize(str(metadata.get("section") or "")))
        tags = metadata.get("tags") or []
        tags_text = " ".join(str(tag) for tag in tags) if isinstance(tags, list) else str(tags)
        tag_tokens = set(tokenize(tags_text))
        title_overlap = token_overlap(meaningful, title_tokens)
        section_overlap = token_overlap(meaningful, section_tokens)
        tag_overlap = token_overlap(meaningful, tag_tokens)
        # Раздел и теги точнее названия документа: общее слово в заголовке
        # («... и обновление ...») может относиться ко всем чанкам.
        weights = [("section", section_overlap, 0.45), ("title", title_overlap, 0.2), ("tags", tag_overlap, 0.35)]
        total_weight = sum(weight for _, _, weight in weights if _)
        if total_weight <= 0:
            return 0.0
        return sum(value * weight for _, value, weight in weights if _) / total_weight

    def search(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        doc_ids: Optional[set[str]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchHit]:
        query = (query or "").strip()
        if not query:
            return []
        self.ensure_ready()
        with self._lock:
            if not self.rows or self.vectors is None or len(self.vectors) == 0:
                return []
            assert self.backend is not None
            backend = self.backend
            rows = self.rows
            vectors = self.vectors
            fingerprint = self.fingerprint

        try:
            query_vector = backend.embed_query(query)
        except Exception as exc:
            logger.exception("Ошибка векторизации запроса: %s", exc)
            return []
        if query_vector.shape[0] != vectors.shape[1]:
            logger.error(
                "Размерность запроса (%s) не совпадает с индексом (%s)",
                query_vector.shape[0],
                vectors.shape[1],
            )
            return []

        semantic = np.asarray(vectors @ query_vector, dtype=np.float32)
        semantic = np.clip(semantic, 0.0, 1.0)
        lexical_raw = backend.lexical_scores(query)
        if lexical_raw is not None and len(lexical_raw) == len(rows):
            lexical = np.clip(np.asarray(lexical_raw, dtype=np.float32), 0.0, 1.0)
        else:
            lexical = np.zeros(len(rows), dtype=np.float32)

        query_tokens = set(tokenize(query))
        query_lower = query.lower().replace("ё", "е")
        scores = 0.62 * semantic + 0.23 * lexical
        for i, row in enumerate(rows):
            content = (row.get("content") or "").lower().replace("ё", "е")
            if len(query_lower) >= 8 and query_lower in content:
                scores[i] += 0.10
            if query_tokens:
                content_tokens = set(tokenize(row.get("content") or ""))
                content_overlap = token_overlap(query_tokens, content_tokens)
                field_overlap = self._field_overlap(row, query_tokens)
                scores[i] += 0.10 * content_overlap
                # Заголовок/раздел — сильный сигнал: вопрос об обновлении
                # должен вести в раздел «Обновление», а не в случайный абзац,
                # где тоже встретилось слово «обновить».
                scores[i] += 0.30 * field_overlap
        scores = np.clip(scores, 0.0, 1.0)

        if doc_ids:
            for i, row in enumerate(rows):
                if row["doc_id"] not in doc_ids:
                    scores[i] = -1.0

        threshold = settings.min_score if min_score is None else min_score
        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        per_doc: dict[str, int] = {}
        limit = top_k or settings.top_k

        for idx in order:
            score = float(scores[idx])
            if score < threshold:
                break
            row = rows[int(idx)]
            if per_doc.get(row["doc_id"], 0) >= 3:
                continue
            metadata = row.get("metadata") or {}
            hits.append(
                SearchHit(
                    chunk_id=row["id"],
                    doc_id=row["doc_id"],
                    doc_title=row.get("title") or row.get("filename") or "Документ",
                    filename=row.get("filename") or "",
                    content=row.get("content") or "",
                    section=metadata.get("section"),
                    page=metadata.get("page"),
                    semantic=float(semantic[idx]),
                    lexical=float(lexical[idx]),
                    score=score,
                )
            )
            per_doc[row["doc_id"]] = per_doc.get(row["doc_id"], 0) + 1
            if len(hits) >= limit:
                break

        if not hits and order.size and threshold <= 0:
            # Страховка: при нулевом пороге отдаём хотя бы лучший чанк.
            idx = int(order[0])
            if scores[idx] >= 0:
                row = rows[idx]
                metadata = row.get("metadata") or {}
                hits.append(
                    SearchHit(
                        chunk_id=row["id"],
                        doc_id=row["doc_id"],
                        doc_title=row.get("title") or row["filename"],
                        filename=row.get("filename") or "",
                        content=row.get("content") or "",
                        section=metadata.get("section"),
                        page=metadata.get("page"),
                        semantic=float(semantic[idx]),
                        lexical=float(lexical[idx]),
                        score=float(scores[idx]),
                    )
                )
        logger.debug("Поиск «%s»: %s результатов", query[:80], len(hits))
        return hits

    # ------------------------------------------------------------------
    def info(self) -> dict:
        with self._lock:
            return {
                "backend": self.backend.label if self.backend else "—",
                "backend_name": self.backend.name if self.backend else "—",
                "chunks": len(self.rows),
                "dimensions": int(self.vectors.shape[1]) if self.vectors is not None else 0,
                "loaded": self.loaded,
                "last_error": self.last_error,
                "updated_at": self.updated_at,
                "fingerprint": (self.fingerprint[:12] if self.fingerprint else ""),
            }


index = RetrievalIndex()
