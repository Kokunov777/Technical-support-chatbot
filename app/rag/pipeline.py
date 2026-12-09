"""RAG-пайплайн: контекстуализация → поиск → генерация ответа."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from ..config import settings
from .index import SearchHit, index
from .llm import LLMClient, LLMError, create_llm_client, describe_llm
from .text_utils import shorten, split_sentences, token_overlap, tokenize

logger = logging.getLogger(__name__)

_CONTINUATION_STARTS = {
    "а", "и", "но", "еще", "ещё", "тогда", "там", "тоже", "также", "это", "этот",
    "эта", "эти", "он", "она", "они", "его", "ее", "её", "их", "почему",
    "зачем", "подробнее", "дальше",
}
_PROBLEM_MARKERS = (
    "не работает", "ошибка", "проблем", "не запуска", "не открыва", "сбой",
    "зависа", "не приход", "не сохраня", "не удается", "не удаётся", "что делать",
)
_ANAPHORA = {
    "его", "ее", "её", "их", "это", "этот", "эта", "эти", "там", "туда",
    "тогда", "такой", "такая", "такое", "такие", "него", "неё", "нее", "ним",
}

_OUT_OF_SCOPE_TEXT = (
    "Этот вопрос не относится к документации {product}. "
    "Ассистент отвечает только по загруженной базе знаний, поэтому не может "
    "подтвердить ответ источниками и не будет выдумывать факты.\n\n"
    "Переформулируйте вопрос, добавив название функции, версию программы или "
    "точный текст ошибки. Если нужной информации нет в базе, обратитесь к "
    "администратору, чтобы добавить соответствующий раздел документации."
)


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)
    provider: str = "extractive"
    provider_label: str = "Локальный экстрактивный режим"
    generative: bool = False
    use_rag: bool = True
    latency_ms: float = 0.0
    query: str = ""
    retrieved: list[dict] = field(default_factory=list)
    error: Optional[str] = None
    # Насколько найденный контекст подтверждает вопрос (0..1).
    # Используется как «ворота заземления»: нерелевантные вопросы
    # не должны получать случайные цитаты.
    grounding: float = 0.0


def contextualize_query(question: str, history: list[dict[str, str]]) -> str:
    """Расширяет короткий/анафорический вопрос предыдущим контекстом.

    Пример: «А как его сбросить?» после «Где изменить пароль?» превращается
    в «Где изменить пароль? Как его сбросить?». Это дешёвая, но полезная
    контекстуализация без дополнительного вызова LLM.
    """
    question = (question or "").strip()
    if not settings.contextualize or not history:
        return question
    user_messages = [m["content"].strip() for m in history if m.get("role") == "user"]
    if not user_messages:
        return question
    previous = user_messages[-1]
    words = re.findall(r"[\wА-Яа-яЁё-]+", question.lower())
    first_word = words[0] if words else ""
    # Не склеиваем любые короткие вопросы с предыдущим: самостоятельный
    # вопрос из 4–5 слов («Как обновить АРМ?») должен искаться отдельно.
    # Контекст нужен только для явных продолжений и анафор
    # («А как его сбросить?», «Почему?», «Подробнее»).
    short = len(words) <= 2
    anaphoric = first_word in _CONTINUATION_STARTS or bool(set(words) & _ANAPHORA)
    if not (short or anaphoric):
        return question
    if previous.lower() == question.lower():
        return question
    return f"{previous}\nУточнение: {question}"


def _is_problem_question(question: str) -> bool:
    q = question.lower().replace("ё", "е")
    return any(marker in q for marker in _PROBLEM_MARKERS)


def _meaningful_tokens(text: str) -> set[str]:
    """Термины вопроса без названия продукта и общих слов вроде «программа»."""
    tokens = set(tokenize(text))
    generic = set(tokenize(settings.product_name)) | {"программ", "настро", "настройк"}
    return (tokens - generic) or tokens


def grounding_score(question: str, hits: list[SearchHit]) -> float:
    """Оценивает, насколько найденные фрагменты действительно отвечают на вопрос.

    Локальная LSA-модель даёт ненулевое косинусное сходство даже для
    посторонних вопросов («Кто президент Франции?»), поэтому одного порога
    по score недостаточно. Здесь считается доля содержательных терминов
    вопроса, которые встречаются в тексте, разделе или заголовке лучших
    фрагментов. Для вопросов вне базы знаний она близка к нулю.
    """
    meaningful = _meaningful_tokens(question)
    if not meaningful:
        return 1.0
    best = 0.0
    for hit in hits[:3]:
        content_cov = token_overlap(meaningful, set(tokenize(hit.content)))
        section_cov = token_overlap(meaningful, set(tokenize(hit.section or "")))
        title_cov = token_overlap(meaningful, set(tokenize(hit.doc_title or "")))
        # Текст весомее заголовка: раздел может совпасть по одному общему
        # слову, но ответ должен подтверждаться содержимым.
        evidence = max(content_cov, 0.9 * section_cov, 0.75 * title_cov)
        best = max(best, evidence)
    return round(best, 4)


def _solution_part(content: str) -> str:
    """Если фрагмент оформлен как «Проблема/Решение», берём решение."""
    match = re.search(
        r"(?:\*\*)?(?:решение|как исправить|что делать)(?:\*\*)?"
        r"\s*[:\-–—]\s*(?:\*\*)?",
        content,
        re.I,
    )
    if match:
        return content[match.end() :]
    return content


def _cause_from_content(content: str) -> str:
    """Извлекает абзац «Причина: ...» из фрагмента FAQ, если он есть."""
    match = re.search(
        r"(?:\*\*)?(?:причина|причины)(?:\*\*)?\s*[:\-–—]\s*(.+?)(?:\n\s*\n|\Z)",
        content,
        re.I | re.S,
    )
    if not match:
        return ""
    cause = " ".join(re.sub(r"\*\*", "", match.group(1)).split())
    return shorten(cause, 320)


def _sentence_score(sentence: str, query_tokens: set[str], *, problem: bool) -> float:
    tokens = set(tokenize(sentence))
    if not tokens:
        return 0.0
    overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
    score = overlap * 2.2
    lower = sentence.lower().replace("ё", "е")
    action_terms = (
        "нажм", "выбер", "откр", "перейд", "введи", "устан", "включ", "провер",
        "использ", "необходим", "следу", "решен", "настро", "обнов", "скача",
        "восстанов", "сброс", "обрат", "сохран",
    )
    if any(term in lower for term in action_terms):
        score += 0.45
    if problem and any(term in lower for term in ("ошибк", "причин", "проблем", "не уда", "сбой")):
        score += 0.35
    if 30 <= len(sentence) <= 380:
        score += 0.2
    if len(sentence) < 20:
        score -= 0.8
    return score


def _select_sentences(
    question: str, hit: SearchHit, *, max_sentences: int = 3
) -> list[str]:
    problem = _is_problem_question(question)
    content = _solution_part(hit.content) if problem else hit.content
    sentences = split_sentences(content)
    if not sentences:
        return []
    query_tokens = set(tokenize(question))
    scored = [
        (_sentence_score(sentence, query_tokens, problem=problem), pos, sentence)
        for pos, sentence in enumerate(sentences)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = [item for item in scored[:max_sentences] if item[0] > 0.15]
    if not chosen:
        chosen = [scored[0]] if scored else []
    chosen.sort(key=lambda item: item[1])
    result: list[str] = []
    seen: list[set[str]] = []
    for _, _, sentence in chosen:
        stem_set = set(tokenize(sentence))
        if any(
            len(stem_set & other) / max(1, len(stem_set | other)) > 0.8
            for other in seen
        ):
            continue
        seen.append(stem_set)
        sentence = sentence.strip()
        if sentence and sentence[-1] not in ".!?…":
            sentence += "."
        result.append(sentence)
    return result


def _citations_from_hits(hits: list[SearchHit]) -> list[dict]:
    return [hit.to_citation(i) for i, hit in enumerate(hits, start=1)]


def _format_sources(citations: list[dict]) -> str:
    parts = []
    for citation in citations[:5]:
        source = citation["document_title"]
        if citation.get("section"):
            source += f", раздел «{citation['section']}»"
        if citation.get("page"):
            source += f", стр. {citation['page']}"
        parts.append(f"[{citation['index']}] {source}")
    return "; ".join(parts)


def extractive_answer(question: str, hits: list[SearchHit]) -> Answer:
    """Собирает ответ из наиболее релевантных предложений найденных чанков."""
    if not hits:
        return Answer(
            text=(
                "В базе знаний не удалось найти информацию по этому вопросу. "
                "Попробуйте переформулировать запрос, указать точный текст ошибки "
                "или загрузите соответствующий раздел документации."
            ),
            provider="extractive",
            provider_label="Локальный экстрактивный режим",
            use_rag=True,
        )

    # Оставляем только фрагменты, близкие к лучшему по релевантности.
    # Это отсекает «соседние» куски документа, которые попали в top-k
    # из-за общих слов, но не относятся к заданному вопросу.
    top_score = max(hit.score for hit in hits)
    cutoff = max(settings.min_score, top_score * 0.65)
    generic_tokens = set(tokenize(settings.product_name)) | {"программ"}
    meaningful = set(tokenize(question)) - generic_tokens or set(tokenize(question))
    relevant: list[SearchHit] = []
    for position, hit in enumerate(hits):
        if position == 0:
            relevant.append(hit)
            continue
        if hit.score < cutoff:
            continue
        # Дополнительный фрагмент берём, только если его раздел или
        # заголовок действительно пересекается с вопросом. Это не даёт
        # добавить в ответ случайный абзац с тем же общим словом.
        section_tokens = set(tokenize(hit.section or ""))
        title_tokens = set(tokenize(hit.doc_title or ""))
        if token_overlap(meaningful, section_tokens) or token_overlap(
            meaningful, title_tokens
        ):
            relevant.append(hit)
        if len(relevant) >= 4:
            break
    if not relevant:
        relevant = hits[:1]
    citations = _citations_from_hits(relevant)
    blocks: list[str] = []
    total_chars = 0
    for idx, hit in enumerate(relevant, start=1):
        sentences = _select_sentences(question, hit, max_sentences=3)
        if not sentences:
            continue
        excerpt = " ".join(sentences)
        if len(excerpt) > 720:
            excerpt = shorten(excerpt, 720)
        excerpt = f"{excerpt} [{idx}]"
        if idx == 1:
            # Для типовых проблем полезно сначала назвать причину, а затем шаги.
            if _is_problem_question(question):
                cause = _cause_from_content(hit.content)
                if cause and cause.lower() not in excerpt.lower():
                    excerpt = f"Причина: {cause} {excerpt}"
            blocks.append(excerpt)
        else:
            title = hit.doc_title
            if hit.section:
                title += f" · {hit.section}"
            blocks.append(f"• **{title}**: {excerpt}")
        total_chars += len(excerpt)
        if total_chars > 1500:
            break

    if not blocks:
        # Крайний случай: отдаём начало лучшего фрагмента.
        blocks = [shorten(hits[0].content, 700) + " [1]"]

    if len(blocks) == 1:
        text = "**Ответ по базе знаний**\n\n" + blocks[0]
    else:
        text = (
            "**Ответ по базе знаний**\n\n"
            + blocks[0]
            + "\n\n**Дополнительно из документации**\n\n"
            + "\n".join(blocks[1:])
        )

    if _is_problem_question(question):
        text += (
            "\n\nЕсли после выполнения шагов проблема сохраняется, обратитесь "
            "в службу поддержки и приложите текст ошибки, версию ПО и скриншот."
        )

    text += f"\n\n**Источники:** {_format_sources(citations)}"
    return Answer(
        text=text,
        citations=citations,
        provider="extractive",
        provider_label="Локальный экстрактивный режим",
        generative=False,
        use_rag=True,
        retrieved=[hit.to_log() for hit in relevant],
    )


def _context_block(hits: list[SearchHit]) -> str:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        meta = []
        if hit.section:
            meta.append(f"раздел: {hit.section}")
        if hit.page:
            meta.append(f"страница: {hit.page}")
        suffix = f" ({'; '.join(meta)})" if meta else ""
        content = hit.content
        if len(content) > 1800:
            content = shorten(content, 1800)
        blocks.append(
            f"[{idx}] Документ: {hit.doc_title}{suffix}\n{content}"
        )
    return "\n\n".join(blocks)


def _system_prompt(use_rag: bool) -> str:
    if use_rag:
        return (
            f"Ты — ассистент технической поддержки программного обеспечения "
            f"{settings.product_name}. Отвечай на русском языке, профессионально, "
            "кратко и по делу.\n\n"
            "Правила:\n"
            "1. Используй ТОЛЬКО информацию из предоставленного контекста базы знаний.\n"
            "2. Если в контексте нет ответа, честно скажи об этом и предложи уточнить "
            "вопрос или обратиться в поддержку. Не выдумывай факты, команды, коды ошибок.\n"
            "3. Ссылайся на источники в формате [1], [2] сразу после соответствующих "
            "утверждений.\n"
            "4. Структурируй ответ: краткий ответ, затем шаги решения (нумерованный "
            "список), затем примечания, если нужно.\n"
            "5. Не упоминай, что ты языковая модель; говори от лица ассистента поддержки."
        )
    return (
        f"Ты — ассистент технической поддержки ПО {settings.product_name}. "
        "Отвечай на русском языке на основе общих знаний. У тебя НЕТ доступа к "
        "документации в этом режиме, поэтому не ссылайся на источники и не "
        "придумывай точные названия кнопок, версии или коды ошибок. Если для "
        "точного ответа нужна документация, скажи об этом."
    )


class RAGService:
    def __init__(self) -> None:
        self.index = index
        self.llm: Optional[LLMClient] = None
        self.llm_error: Optional[str] = None
        self._init_llm()

    def _init_llm(self) -> None:
        try:
            self.llm = create_llm_client()
        except Exception as exc:  # pragma: no cover
            logger.exception("Ошибка инициализации LLM: %s", exc)
            self.llm = None
            self.llm_error = str(exc)

    def info(self) -> dict:
        llm_info = describe_llm(self.llm)
        return {
            "llm": llm_info,
            "index": self.index.info(),
            "use_rag_default": True,
        }

    def answer(
        self,
        question: str,
        *,
        history: Optional[list[dict[str, str]]] = None,
        use_rag: bool = True,
        top_k: Optional[int] = None,
    ) -> Answer:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return Answer(
                text="Введите вопрос.",
                provider="extractive",
                provider_label="—",
                latency_ms=0.0,
            )
        history = history or []
        query = contextualize_query(question, history) if use_rag else question
        hits: list[SearchHit] = []
        confidence = 0.0
        if use_rag:
            hits = self.index.search(query, top_k=top_k)
            if not hits:
                # Мягкий порог: иногда лучший чанк чуть ниже отсечки.
                hits = self.index.search(query, top_k=min(3, top_k or 3), min_score=0.0)
            if hits:
                confidence = grounding_score(query, hits)
                if confidence < settings.min_grounding:
                    # Вопрос вне предметной области: найденные чанки лишь
                    # шумят из-за LSA-сходства. Не показываем ложные цитаты.
                    logger.info(
                        "Отклонён нерелевантный вопрос (grounding=%.2f): %s",
                        confidence,
                        question[:120],
                    )
                    return Answer(
                        text=_OUT_OF_SCOPE_TEXT.format(product=settings.product_name),
                        citations=[],
                        provider="extractive",
                        provider_label="Локальный экстрактивный режим",
                        use_rag=True,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        query=query,
                        grounding=confidence,
                    )

        if use_rag and not hits:
            result = Answer(
                text=(
                    "В загруженной базе знаний не нашлось информации по этому вопросу. "
                    "Уточните запрос (например, добавьте название функции или текст "
                    "ошибки) либо обратитесь к администратору, чтобы дополнить документацию."
                ),
                citations=[],
                provider="extractive",
                provider_label="Локальный экстрактивный режим",
                use_rag=True,
                latency_ms=(time.perf_counter() - started) * 1000,
                query=query,
            )
            return result

        if not use_rag:
            if self.llm is None:
                result = Answer(
                    text=(
                        "Режим без RAG отключён на уровне демо-конфигурации: внешняя LLM "
                        "не подключена, поэтому ассистент не может ответить из общих знаний. "
                        "Включите RAG, чтобы получить ответ по документации, или настройте "
                        "OPENAI_API_KEY / YANDEX_API_KEY / GIGACHAT_* / Ollama в файле .env."
                    ),
                    citations=[],
                    provider="extractive",
                    provider_label="Локальный экстрактивный режим",
                    use_rag=False,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    query=question,
                )
                return result
            prompt = question
        else:
            prompt = (
                "Контекст из базы знаний:\n\n"
                f"{_context_block(hits)}\n\n"
                f"Вопрос пользователя: {question}\n\n"
                "Ответь по контексту и укажи источники в квадратных скобках."
            )

        messages = [
            {"role": m["role"], "content": shorten(m["content"], 1400)}
            for m in history[-6:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        messages.append({"role": "user", "content": prompt})

        if self.llm is not None:
            try:
                text = self.llm.generate(_system_prompt(use_rag), messages)
                if not text:
                    raise LLMError("Пустой ответ LLM")
                citations = _citations_from_hits(hits) if use_rag else []
                if use_rag and citations and "[1]" not in text and "[" not in text:
                    text += f"\n\n**Источники:** {_format_sources(citations)}"
                info = describe_llm(self.llm)
                return Answer(
                    text=text,
                    citations=citations,
                    provider=str(info["provider"]),
                    provider_label=str(info["label"]),
                    generative=True,
                    use_rag=use_rag,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    query=query,
                    retrieved=[hit.to_log() for hit in hits],
                    grounding=confidence,
                )
            except Exception as exc:
                logger.exception("Ошибка LLM: %s", exc)
                self.llm_error = str(exc)
                if not use_rag:
                    return Answer(
                        text=(
                            "Не удалось получить ответ от внешней LLM. "
                            "Проверьте настройки провайдера в .env или включите RAG."
                        ),
                        provider="extractive",
                        provider_label="Локальный экстрактивный режим",
                        use_rag=False,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        query=question,
                        error=str(exc),
                    )
                fallback = extractive_answer(question, hits)
                fallback.text = (
                    "⚠️ Внешняя LLM сейчас недоступна, поэтому ответ собран локально "
                    "из найденных фрагментов документации.\n\n" + fallback.text
                )
                fallback.latency_ms = (time.perf_counter() - started) * 1000
                fallback.query = query
                fallback.grounding = confidence
                fallback.error = str(exc)
                return fallback

        # Экстрактивный режим (без LLM).
        if use_rag:
            result = extractive_answer(question, hits)
            result.latency_ms = (time.perf_counter() - started) * 1000
            result.query = query
            result.grounding = confidence
            return result
        return Answer(
            text=(
                "Внешняя LLM не подключена, поэтому режим без RAG недоступен. "
                "Настройте провайдера в .env или включите RAG."
            ),
            provider="extractive",
            provider_label="Локальный экстрактивный режим",
            use_rag=False,
            latency_ms=(time.perf_counter() - started) * 1000,
            query=question,
        )


pipeline = RAGService()
