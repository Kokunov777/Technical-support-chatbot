"""Парсинг документов PDF / DOCX / TXT / MD.

Без LangChain: для учебного проекта достаточно явно контролируемых блоков текста.
Поддерживает YAML front matter в начале Markdown/TXT для метаданных базы знаний.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:[-–—]\s*)?\d{1,4}(?:\s*[-–—])?\s*$")
_MULTISPACE_RE = re.compile(r"[ \t\u00a0]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


@dataclass
class Block:
    text: str
    section: Optional[str] = None
    page: Optional[int] = None
    meta: dict = field(default_factory=dict)


@dataclass
class LoadedDocument:
    title: str
    blocks: list[Block]
    pages: int
    ext: str
    meta: dict = field(default_factory=dict)

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


class DocumentError(RuntimeError):
    pass


def _clean_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and ((value[0] == value[-1] == '"') or (value[0] == value[-1] == "'")):
        value = value[1:-1]
    return value.strip()


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    """Разбирает минимальный YAML-подобный front matter.

    Поддерживаются формы:
      key: value
      key: [a, b, c]
      key:
        - a
        - b
    """
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        return {}, raw

    meta: dict[str, object] = {}
    current_list_key: str | None = None
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        list_item = re.match(r"^\s*-\s+(.+?)\s*$", line)
        if list_item and current_list_key:
            value = meta.setdefault(current_list_key, [])
            if isinstance(value, list):
                value.append(_clean_scalar(list_item.group(1)))
            continue

        key_value = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*?)\s*$", line)
        if not key_value:
            current_list_key = None
            continue
        key, value = key_value.group(1), key_value.group(2)
        if value == "":
            meta[key] = []
            current_list_key = key
            continue
        current_list_key = None
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            meta[key] = (
                [_clean_scalar(part) for part in inner.split(",") if part.strip()]
                if inner
                else []
            )
        else:
            meta[key] = _clean_scalar(value)

    return meta, raw[match.end():]


def _normalize_tags(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = re.split(r"[,;]", value)
    else:
        items = [str(value)]
    seen: set[str] = set()
    tags: list[str] = []
    for item in items:
        tag = str(item).strip().lower()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        tags.append(tag)
    return tags


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _CONTROL_RE.sub(" ", text)
    lines = []
    for line in text.split("\n"):
        line = _MULTISPACE_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
        elif lines and lines[-1] != "":
            lines.append("")
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _looks_like_title(line: str) -> bool:
    line = line.strip()
    return 0 < len(line) <= 140 and not line.endswith((".", ";"))


def _title_from_filename(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"^[\d\s._-]+", "", stem)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    if not stem:
        stem = path.stem
    return stem[:1].upper() + stem[1:]


def _best_title(candidates: list[str], path: Path) -> str:
    for candidate in candidates:
        candidate = (candidate or "").strip()
        if _looks_like_title(candidate):
            return candidate
    return _title_from_filename(path)


def _remove_repeated_headers(pages: list[str]) -> list[str]:
    """Убирает колонтитулы/номера страниц, повторяющиеся на большинстве страниц."""
    if len(pages) < 3:
        filtered = []
        for page in pages:
            lines = [ln for ln in page.split("\n") if not _PAGE_NUMBER_RE.match(ln)]
            filtered.append("\n".join(lines))
        return filtered

    counts: dict[str, int] = {}
    for page in pages:
        for line in {ln.strip() for ln in page.split("\n") if ln.strip()}:
            if len(line) <= 120:
                counts[line] = counts.get(line, 0) + 1

    threshold = max(3, int(len(pages) * 0.6))
    repeated = {line for line, count in counts.items() if count >= threshold}
    result = []
    for page in pages:
        kept = []
        for line in page.split("\n"):
            stripped = line.strip()
            if stripped in repeated or _PAGE_NUMBER_RE.match(stripped):
                continue
            kept.append(line)
        result.append("\n".join(kept))
    return result


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _load_pdf(path: Path) -> LoadedDocument:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover
        raise DocumentError("Для чтения PDF нужен пакет pypdf.") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentError(f"Не удалось открыть PDF: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception as exc:
            raise DocumentError("PDF защищён паролем и не может быть прочитан.") from exc

    raw_pages: list[str] = []
    for page in reader.pages:
        try:
            raw_pages.append(page.extract_text() or "")
        except Exception:
            raw_pages.append("")

    pages = _remove_repeated_headers([clean_text(p) for p in raw_pages])
    blocks: list[Block] = []
    for index, text in enumerate(pages, start=1):
        if text.strip():
            blocks.append(Block(text=text, page=index))

    if not blocks:
        raise DocumentError(
            "В PDF не найден текстовый слой. Возможно, документ отсканирован; "
            "требуется OCR."
        )

    meta_title = ""
    try:
        meta_title = (reader.metadata or {}).get("/Title", "") or ""
    except Exception:
        meta_title = ""
    first_line = next((ln for ln in pages[0].split("\n") if ln.strip()), "") if pages else ""
    title = _best_title([meta_title, first_line], path)

    return LoadedDocument(
        title=title,
        blocks=blocks,
        pages=len(reader.pages),
        ext=".pdf",
        meta={"pdf_title": meta_title},
    )


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
def _load_docx(path: Path) -> LoadedDocument:
    try:
        from docx import Document as DocxDocument
    except Exception as exc:  # pragma: no cover
        raise DocumentError("Для чтения DOCX нужен пакет python-docx.") from exc

    try:
        document = DocxDocument(str(path))
    except Exception as exc:
        raise DocumentError(f"Не удалось открыть DOCX: {exc}") from exc

    blocks: list[Block] = []
    current_section: Optional[str] = None
    buffer: list[str] = []
    title_candidates: list[str] = []

    def flush() -> None:
        nonlocal buffer
        text = clean_text("\n".join(buffer))
        if text:
            blocks.append(Block(text=text, section=current_section))
        buffer = []

    for paragraph in document.paragraphs:
        text = (paragraph.text or "").strip()
        if not text:
            if buffer and buffer[-1] != "":
                buffer.append("")
            continue
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        style_lower = style.lower()
        is_heading = (
            "heading" in style_lower
            or "title" in style_lower
            or "заголов" in style_lower
        )
        if is_heading:
            flush()
            current_section = text
            title_candidates.append(text)
        else:
            buffer.append(text)
    flush()

    # Таблицы добавляем отдельными блоками (формат «Вопрос | Ответ»).
    for table in getattr(document, "tables", []):
        rows: list[str] = []
        for row in table.rows:
            cells = [clean_text(cell.text) for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            blocks.append(Block(text="\n".join(rows), section=current_section))

    if not blocks:
        raise DocumentError("DOCX не содержит текста.")

    props_title = ""
    try:
        props_title = (document.core_properties.title or "").strip()
    except Exception:
        props_title = ""
    title = _best_title([props_title] + title_candidates, path)
    pages = max(1, math.ceil(sum(len(b.text) for b in blocks) / 1800))

    return LoadedDocument(
        title=title,
        blocks=blocks,
        pages=pages,
        ext=".docx",
        meta={"paragraphs": len(document.paragraphs)},
    )


# ---------------------------------------------------------------------------
# TXT / MD
# ---------------------------------------------------------------------------
def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _load_text(path: Path) -> LoadedDocument:
    raw = _read_text_file(path)
    meta, body = _parse_front_matter(raw)
    text = clean_text(body)
    if not text.strip():
        raise DocumentError("Файл пуст.")

    meta = dict(meta)
    meta["tags"] = _normalize_tags(meta.get("tags"))
    for key in ("level", "type", "audience", "product_version", "title"):
        if meta.get(key) is not None:
            meta[key] = str(meta[key]).strip()

    blocks: list[Block] = []
    current_section: Optional[str] = None
    buffer: list[str] = []
    title_candidates: list[str] = []
    if meta.get("title"):
        title_candidates.append(str(meta["title"]))

    def flush() -> None:
        nonlocal buffer
        merged = clean_text("\n".join(buffer))
        if merged:
            blocks.append(Block(text=merged, section=current_section))
        buffer = []

    for line in text.split("\n"):
        heading = _HEADING_RE.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            current_section = heading.group(2).strip()
            if level == 1:
                title_candidates.insert(0, current_section)
            else:
                title_candidates.append(current_section)
            continue
        buffer.append(line)
    flush()

    if not blocks:
        blocks.append(Block(text=text))

    title = _best_title(title_candidates, path)
    pages = max(1, math.ceil(len(text) / 1800))
    return LoadedDocument(
        title=title,
        blocks=blocks,
        pages=pages,
        ext=path.suffix.lower(),
        meta=meta,
    )


# ---------------------------------------------------------------------------
def load_document(path: str | Path) -> LoadedDocument:
    path = Path(path)
    if not path.is_file():
        raise DocumentError(f"Файл не найден: {path.name}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Формат «{ext or 'без расширения'}» не поддерживается. "
            "Допустимы PDF, DOCX, TXT и MD."
        )
    if ext == ".pdf":
        loaded = _load_pdf(path)
    elif ext == ".docx":
        loaded = _load_docx(path)
    else:
        loaded = _load_text(path)

    if loaded.chars < 20:
        raise DocumentError("Документ содержит слишком мало текста для индексации.")
    return loaded
