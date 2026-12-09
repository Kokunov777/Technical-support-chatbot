"""Пакет RAG: загрузка документов, чанкинг, эмбеддинги, поиск и генерация."""

from .loaders import SUPPORTED_EXTENSIONS, DocumentError, load_document
from .chunker import chunk_document

__all__ = ["SUPPORTED_EXTENSIONS", "DocumentError", "load_document", "chunk_document"]
