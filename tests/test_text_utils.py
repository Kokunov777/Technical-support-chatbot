"""Тесты токенизации, стемминга и вспомогательных функций."""

from app.rag.text_utils import (
    shorten,
    split_sentences,
    stem,
    token_overlap,
    tokenize,
    unique_tokens,
)


def test_stem_merges_word_forms():
    assert stem("пароль") == stem("пароля") == "парол"
    assert stem("обновить").startswith("обнов")


def test_tokenize_removes_stopwords_and_short_words():
    tokens = tokenize("Как сбросить пароль у пользователя?")
    assert "сброс" in tokens
    assert "парол" in tokens
    assert "как" not in tokens
    assert "у" not in tokens


def test_token_overlap_fuzzy_prefix():
    assert token_overlap({"обнов"}, {"обновление"}) == 1.0
    assert token_overlap({"парол"}, {"пароль"}) == 1.0
    assert token_overlap({"президент"}, {"пароль", "сервер"}) == 0.0


def test_unique_tokens_returns_set():
    tokens = unique_tokens("Пароль пароля паролем")
    assert tokens == {"парол"}


def test_split_sentences():
    parts = split_sentences("Первое предложение. Второе предложение! Третье?")
    assert parts == ["Первое предложение.", "Второе предложение!", "Третье?"]


def test_shorten_respects_limit_and_adds_ellipsis():
    text = "слово " * 100
    result = shorten(text, 40)
    assert len(result) <= 41
    assert result.endswith("…")
