"""Токенизация, лёгкий стемминг и разбиение на предложения.

Лёгкий стеммер не претендует на лингвистическую точность: он нужен только
для того, чтобы «пароль», «пароля» и «паролем» считались одним термином.
Это заметно улучшает лексический поиск по русскоязычной документации.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[«\"(]?[A-ZА-ЯЁ0-9])")

STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой",
    "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех", "никогда",
    "можно", "при", "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них", "какая",
    "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой",
    "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более",
    "всегда", "конечно", "всю", "между", "это", "если", "всё", "этот", "эта",
}

# Суффиксы отсортированы по убыванию длины.
_SUFFIXES = sorted(
    {
        "иями", "ями", "ами", "ыми", "ими", "ого", "его", "ому", "ему", "ыми",
        "ией", "еей", "ует", "ает", "яет", "уют", "ают", "яют", "ился", "илась",
        "ться", "тся", "ешь", "ишь", "ете", "ите", "ует", "уют", "ать", "ять",
        "ить", "еть", "овать", "евать", "ение", "ание", "ость", "есть", "ний",
        "ная", "ное", "ные", "ный", "ких", "ких", "ому", "его", "ему", "ых",
        "их", "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ой", "ей", "ом",
        "ем", "ам", "ям", "ах", "ях", "ов", "ев", "ью", "ия", "ие", "ии", "ей",
        "ую", "юю", "а", "я", "о", "е", "ы", "и", "у", "ю", "ь",
    },
    key=len,
    reverse=True,
)


def stem(token: str) -> str:
    token = token.lower().replace("ё", "е")
    if not token:
        return token
    if not re.search(r"[а-я]", token):
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = []
    for raw in _WORD_RE.findall(text.lower().replace("ё", "е")):
        if len(raw) < 2:
            continue
        if remove_stopwords and raw in STOPWORDS:
            continue
        tokens.append(stem(raw))
    return tokens


def unique_tokens(text: str) -> set[str]:
    return set(tokenize(text))


def token_overlap(query_tokens: set[str], target_tokens: set[str]) -> float:
    """Доля токенов запроса, найденных в целевом тексте.

    Совпадением считается также общий пятибуквенный префикс: лёгкий
    стеммер приводит «обновить» к «обнов», а «обновление» — к «обновл».
    Без этого важный раздел «Обновление» проигрывал случайному упоминанию
    слова в другом документе.
    """
    if not query_tokens or not target_tokens:
        return 0.0
    target_list = list(target_tokens)
    matched = 0
    for query_token in query_tokens:
        found = False
        for target in target_list:
            if query_token == target:
                found = True
                break
            if len(query_token) >= 5 and len(target) >= 5:
                prefix = query_token[:5]
                if target.startswith(prefix) or query_token.startswith(target[:5]):
                    found = True
                    break
        if found:
            matched += 1
    return matched / len(query_tokens)


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or [text]


def shorten(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,.;:-") + "…"
