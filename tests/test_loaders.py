"""Тесты загрузки PDF / DOCX / TXT / MD."""

import pytest

from app.rag.loaders import DocumentError, load_document

from .helpers import make_docx, make_pdf, make_txt


def test_load_txt_sections_and_title(tmp_path):
    path = make_txt(tmp_path / "export.txt")
    loaded = load_document(path)

    assert loaded.ext == ".txt"
    assert loaded.title == "Инструкция по экспорту"
    assert loaded.chars > 50
    assert any(block.section == "Экспорт в Excel" for block in loaded.blocks)
    joined = "\n".join(block.text for block in loaded.blocks)
    assert "Экспорт" in joined


def test_load_docx_headings(tmp_path):
    path = make_docx(tmp_path / "backup.docx")
    loaded = load_document(path)

    assert loaded.ext == ".docx"
    assert loaded.title == "Руководство по резервному копированию"
    assert loaded.pages >= 1
    assert any(block.section == "Настройка расписания" for block in loaded.blocks)
    joined = "\n".join(block.text for block in loaded.blocks)
    assert "резервные копии" in joined.lower()


def test_load_pdf_text_layer(tmp_path):
    path = make_pdf(
        tmp_path / "manual.pdf",
        "Backup configuration guide. Create a schedule and store copies for 30 days.",
    )
    loaded = load_document(path)

    assert loaded.ext == ".pdf"
    assert loaded.pages == 1
    assert loaded.chars > 20
    joined = "\n".join(block.text for block in loaded.blocks).lower()
    assert "backup" in joined
    assert loaded.blocks[0].page == 1


def test_unsupported_extension(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(DocumentError):
        load_document(path)


def test_empty_text_file(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(DocumentError):
        load_document(path)


def test_cyrillic_cp1251_is_decoded(tmp_path):
    path = tmp_path / "cp1251.txt"
    path.write_bytes("# Экспорт\n\nТекст в кодировке Windows-1251.".encode("cp1251"))
    loaded = load_document(path)
    assert loaded.title == "Экспорт"
    assert "Windows-1251" in loaded.blocks[0].text


def test_front_matter_metadata_is_parsed(tmp_path):
    path = tmp_path / "faq.md"
    path.write_text(
        "---\n"
        "title: Как сбросить пароль\n"
        "level: faq\n"
        "type: faq\n"
        "tags: [пароль, доступ, безопасность]\n"
        "product_version: 4.2\n"
        "audience: пользователи\n"
        "---\n\n"
        "# Как сбросить пароль\n\n"
        "Нажмите «Забыли пароль?» на странице входа.\n",
        encoding="utf-8",
    )
    loaded = load_document(path)

    assert loaded.title == "Как сбросить пароль"
    assert loaded.meta["level"] == "faq"
    assert loaded.meta["type"] == "faq"
    assert loaded.meta["product_version"] == "4.2"
    assert loaded.meta["tags"] == ["пароль", "доступ", "безопасность"]
    joined = "\n".join(block.text for block in loaded.blocks)
    assert "Забыли пароль" in joined
    assert "product_version" not in joined


def test_front_matter_multiline_tags(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text(
        "---\n"
        "title: Настройка SMTP\n"
        "tags:\n"
        "  - smtp\n"
        "  - почта\n"
        "  - уведомления\n"
        "---\n\n"
        "# Настройка SMTP\n\n"
        "Укажите хост, порт и логин почтового сервера.\n",
        encoding="utf-8",
    )
    loaded = load_document(path)
    assert loaded.meta["tags"] == ["smtp", "почта", "уведомления"]


def test_markdown_without_front_matter_still_works(tmp_path):
    path = tmp_path / "plain.md"
    path.write_text("# Простая статья\n\nТекст без метаданных.\n", encoding="utf-8")
    loaded = load_document(path)
    assert loaded.title == "Простая статья"
    assert loaded.meta.get("tags") == []
