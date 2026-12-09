"""Тесты поиска, контекстуализации и «ворот заземления» RAG."""

import pytest

from app.rag.index import index
from app.rag.pipeline import contextualize_query, grounding_score, pipeline


@pytest.fixture(scope="module", autouse=True)
def _ready(client):
    index.ensure_ready()
    assert index.info()["chunks"] > 0


def test_search_finds_password_section():
    hits = index.search("Как сбросить пароль пользователя?")
    assert hits
    assert any("парол" in (hit.section or "").lower() for hit in hits)
    assert hits[0].score >= 0.2


def test_in_domain_answer_has_citations():
    answer = pipeline.answer("Что делать при ошибке ERR-101?")
    assert answer.use_rag is True
    assert answer.citations
    assert answer.grounding >= 0.25
    assert answer.provider == "extractive"
    assert "ERR-101" in answer.text or "ERR-101" in answer.citations[0]["excerpt"]


def test_grounding_scores_separate_domains():
    in_hits = index.search("Как обновить программу?")
    out_hits = index.search("Кто президент Франции?")
    assert grounding_score("Как обновить программу?", in_hits) >= 0.25
    assert grounding_score("Кто президент Франции?", out_hits) < 0.25


@pytest.mark.parametrize(
    "question",
    [
        "Кто президент Франции?",
        "Какая погода в Москве?",
        "Как приготовить борщ?",
        "Расскажи анекдот",
    ],
)
def test_out_of_domain_is_rejected(question):
    answer = pipeline.answer(question)
    assert answer.citations == []
    assert "не относится" in answer.text
    assert answer.grounding < 0.25


def test_contextualize_short_follow_up():
    history = [{"role": "user", "content": "Где изменить пароль?"}]
    query = contextualize_query("А как его сбросить?", history)
    assert "Где изменить пароль?" in query
    assert "сбросить" in query


def test_contextualize_keeps_standalone_question():
    history = [{"role": "user", "content": "Где изменить пароль?"}]
    query = contextualize_query("Как обновить программу?", history)
    assert query == "Как обновить программу?"


def test_answer_without_rag_explains_unavailable_llm():
    answer = pipeline.answer("Как сбросить пароль?", use_rag=False)
    assert answer.use_rag is False
    assert answer.citations == []
    assert "RAG" in answer.text
