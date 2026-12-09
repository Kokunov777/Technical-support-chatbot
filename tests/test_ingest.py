"""Тесты рекурсивного обхода базы знаний."""

from app.ingest import _knowledge_files


def test_knowledge_files_recursive_and_skips_service_paths(tmp_path):
    (tmp_path / "01_fast_answers").mkdir()
    (tmp_path / "01_fast_answers" / "faq.md").write_text("# FAQ\n\nОтвет.", encoding="utf-8")
    (tmp_path / "02_guides" / "nested").mkdir(parents=True)
    (tmp_path / "02_guides" / "nested" / "guide.txt").write_text("Руководство.", encoding="utf-8")
    (tmp_path / "_archive").mkdir()
    (tmp_path / "_archive" / "old.md").write_text("Архив.", encoding="utf-8")
    (tmp_path / "_README.md").write_text("Служебный файл.", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.md").write_text("Скрытый файл.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"not a document")

    found = {path.relative_to(tmp_path).as_posix() for path in _knowledge_files(tmp_path)}

    assert found == {"01_fast_answers/faq.md", "02_guides/nested/guide.txt"}


def test_knowledge_files_returns_empty_for_missing_root(tmp_path):
    assert _knowledge_files(tmp_path / "missing") == []
