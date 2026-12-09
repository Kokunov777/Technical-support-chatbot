"""Тесты чанкинга документов из базы знаний."""

from app.rag.chunker import chunk_document
from app.rag.loaders import Block, LoadedDocument


def _document(text: str, *, section: str = "Раздел", page: int = 1, meta: dict | None = None) -> LoadedDocument:
    return LoadedDocument(
        title="Тестовый документ",
        blocks=[Block(text=text, section=section, page=page)],
        pages=1,
        ext=".txt",
        meta=meta or {},
    )


def test_chunks_have_unique_ids_and_metadata():
    text = "\n\n".join(
        f"Абзац номер {i}. " + "Это достаточно длинный текст для проверки разбиения на фрагменты. " * 4
        for i in range(8)
    )
    chunks = chunk_document("doc-1", _document(text), chunk_size=300, chunk_overlap=60)

    assert len(chunks) >= 2
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk["metadata"]["section"] == "Раздел"
        assert chunk["metadata"]["page"] == 1
        assert chunk["metadata"]["title"] == "Тестовый документ"
        assert len(chunk["content"]) >= 20


def test_overlap_between_neighbours():
    sentence = "Повторяющееся предложение для проверки перекрытия фрагментов. "
    text = sentence * 30
    chunks = chunk_document("doc-2", _document(text), chunk_size=300, chunk_overlap=120)

    assert len(chunks) >= 2
    # Хвост первого чанка должен встречаться в начале следующего.
    tail = chunks[0]["content"][-40:].strip()
    assert tail.split(" ")[-3:] and tail in chunks[1]["content"]


def test_small_fragments_are_merged():
    text = "Короткий абзац."
    chunks = chunk_document("doc-3", _document(text), chunk_size=300, chunk_overlap=50)
    # Слишком короткий текст не индексируется.
    assert chunks == []


def test_front_matter_metadata_is_propagated_to_chunks():
    meta = {
        "level": "faq",
        "type": "faq",
        "tags": ["пароль", "доступ"],
        "product_version": "4.2",
        "audience": "пользователи",
    }
    text = "Нажмите «Забыли пароль?» на странице входа. " * 10
    chunks = chunk_document("doc-4", _document(text, meta=meta), chunk_size=300, chunk_overlap=40)

    assert chunks
    for chunk in chunks:
        chunk_meta = chunk["metadata"]
        assert chunk_meta["level"] == "faq"
        assert chunk_meta["type"] == "faq"
        assert chunk_meta["tags"] == ["пароль", "доступ"]
        assert chunk_meta["product_version"] == "4.2"
        assert chunk_meta["audience"] == "пользователи"
