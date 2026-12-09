"""Чанкинг документов.

Используется «рекурсивное» разбиение: сначала по абзацам, затем по
предложениям, затем по словам. Соседние чанки перекрываются, чтобы не
терять контекст на границе.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Optional

from .loaders import Block, LoadedDocument

_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[«\"(]?[A-ZА-ЯЁ0-9])")
_WHITESPACE_RE = re.compile(r"\s+")


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or [text]


def _split_by_words(text: str, limit: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    parts: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if current and length + extra > limit:
            parts.append(" ".join(current))
            current = [word]
            length = len(word)
        else:
            current.append(word)
            length += extra
    if current:
        parts.append(" ".join(current))
    return parts


def _paragraph_parts(paragraph: str, size: int) -> list[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    if len(paragraph) <= size:
        return [paragraph]

    sentences = _split_sentences(paragraph)
    if len(sentences) == 1:
        return _split_by_words(paragraph, size)

    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > size:
            if current:
                parts.append(current)
                current = ""
            parts.extend(_split_by_words(sentence, size))
            continue
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > size:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _tail(text: str, limit: int) -> str:
    """Хвост текста длиной ~limit символов, выровненный по границе слова."""
    if limit <= 0 or not text:
        return ""
    tail = text[-limit:]
    if len(text) > limit:
        space = tail.find(" ")
        if 0 <= space < len(tail) - 1:
            tail = tail[space + 1 :]
    return tail.strip()


def _pack(parts: Iterable[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not current:
            current = part
            continue
        candidate = f"{current}\n\n{part}"
        if len(candidate) <= size:
            current = candidate
        else:
            chunks.append(current)
            prefix = _tail(current, overlap)
            current = f"{prefix}\n\n{part}" if prefix else part
            # Если из-за перекрытия чанк стал слишком большим — режем часть.
            if len(current) > size * 1.25:
                chunks.extend(_split_by_words(current, size)[:-1])
                current = _split_by_words(current, size)[-1]
    if current.strip():
        chunks.append(current.strip())

    # Склеиваем слишком короткие хвосты с предыдущим чанком.
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < 120 and len(merged[-1]) + len(chunk) + 2 <= int(size * 1.35):
            merged[-1] = f"{merged[-1]}\n\n{chunk}"
        else:
            merged.append(chunk)
    return merged


def _chunk_block(block: Block, size: int, overlap: int) -> list[str]:
    text = block.text.strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]
    parts: list[str] = []
    for paragraph in paragraphs:
        parts.extend(_paragraph_parts(paragraph, size))
    return _pack(parts, size, overlap)


def chunk_document(
    doc_id: str,
    document: LoadedDocument,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
) -> list[dict]:
    """Превращает загруженный документ в список чанков для индексации."""
    size = max(300, chunk_size)
    overlap = max(0, min(chunk_overlap, size // 2))
    chunks: list[dict] = []
    for block in document.blocks:
        for text in _chunk_block(block, size, overlap):
            text = _WHITESPACE_RE.sub(" ", text).strip() if "\n" not in text else text.strip()
            if len(text) < 20:
                continue
            index = len(chunks)
            digest = hashlib.sha1(
                f"{doc_id}:{index}:{text[:200]}".encode("utf-8")
            ).hexdigest()[:24]
            metadata = {
                "section": block.section,
                "page": block.page,
                "title": document.title,
                "ext": document.ext,
            }
            for key in ("level", "type", "audience", "product_version"):
                value = document.meta.get(key)
                if value:
                    metadata[key] = value
            tags = document.meta.get("tags") or []
            if tags:
                metadata["tags"] = list(tags)
            chunks.append(
                {
                    "id": digest,
                    "chunk_index": index,
                    "content": text,
                    "metadata": metadata,
                }
            )
    return chunks
