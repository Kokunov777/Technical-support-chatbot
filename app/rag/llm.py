"""Интеграция с LLM: OpenAI, YandexGPT, GigaChat, Ollama.

Каждый провайдер реализует единый интерфейс ``generate``. Если ни один
провайдер не настроен, приложение работает в экстрактивном режиме
(ответ собирается из найденных фрагментов документов) — это позволяет
проверить весь RAG-пайплайн без API-ключей.
"""

from __future__ import annotations

import base64
import logging
import time
import uuid
import warnings
from typing import Optional

import httpx

from ..config import settings
from ..security import basic_auth_header

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMClient:
    provider = "base"
    label = "LLM"
    model = ""

    def __init__(self) -> None:
        self.timeout = settings.llm_timeout
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        raise NotImplementedError

    def info(self) -> dict:
        return {"provider": self.provider, "label": self.label, "model": self.model}


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self) -> None:
        super().__init__()
        if not settings.openai_api_key:
            raise LLMError("Не задан OPENAI_API_KEY")
        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_model
        self.label = f"OpenAI · {self.model}"

    def generate(self, system, messages, *, temperature=None, max_tokens=None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": (
                self.temperature if temperature is None else temperature
            ),
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            if response.status_code >= 400:
                # Некоторые новые модели принимают только max_completion_tokens
                # и не поддерживают temperature.
                detail = response.text[:400]
                retry_payload = dict(payload)
                retry_payload.pop("temperature", None)
                retry_payload["max_completion_tokens"] = retry_payload.pop("max_tokens")
                retry = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=retry_payload,
                )
                if retry.status_code >= 400:
                    raise LLMError(
                        f"OpenAI: HTTP {response.status_code} {detail}"
                    )
                response = retry
            data = response.json()
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"OpenAI: неожиданный ответ {str(data)[:300]}") from exc


class YandexGPTClient(LLMClient):
    provider = "yandex"

    def __init__(self) -> None:
        super().__init__()
        if not settings.yandex_api_key or not settings.yandex_folder_id:
            raise LLMError("Не заданы YANDEX_API_KEY и/или YANDEX_FOLDER_ID")
        self.model = settings.yandex_model
        self.label = f"YandexGPT · {self.model}"
        self.url = f"{settings.yandex_base_url.rstrip('/')}/completion"

    def generate(self, system, messages, *, temperature=None, max_tokens=None) -> str:
        payload = {
            "modelUri": f"gpt://{settings.yandex_folder_id}/{self.model}/latest",
            "completionOptions": {
                "stream": False,
                "temperature": self.temperature if temperature is None else temperature,
                "maxTokens": str(max_tokens or self.max_tokens),
            },
            "messages": [
                {"role": "system", "text": system},
                *[
                    {"role": m["role"], "text": m["content"]}
                    for m in messages
                    if m.get("role") in {"user", "assistant", "system"}
                ],
            ],
        }
        headers = {
            "Authorization": f"Api-Key {settings.yandex_api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self.url, headers=headers, json=payload)
        if response.status_code >= 400:
            raise LLMError(f"YandexGPT: HTTP {response.status_code} {response.text[:400]}")
        data = response.json()
        try:
            return data["result"]["alternatives"][0]["message"]["text"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"YandexGPT: неожиданный ответ {str(data)[:300]}") from exc


class GigaChatClient(LLMClient):
    provider = "gigachat"

    def __init__(self) -> None:
        super().__init__()
        if not settings.gigachat_access_token and not (
            settings.gigachat_client_id and settings.gigachat_client_secret
        ):
            raise LLMError("Не заданы GIGACHAT_ACCESS_TOKEN или client_id/client_secret")
        self.model = settings.gigachat_model
        self.label = f"GigaChat · {self.model}"
        self._token: Optional[str] = settings.gigachat_access_token or None
        self._token_expires = 0.0
        self._verify_ssl = settings.gigachat_verify_ssl
        if not self._verify_ssl:
            warnings.filterwarnings("ignore", message="Unverified HTTPS request")

    def _get_token(self) -> str:
        if self._token and time.time() < self._token_expires - 60:
            return self._token
        if settings.gigachat_access_token and not self._token_expires:
            # Статический токен из .env — используем как есть.
            return settings.gigachat_access_token
        headers = {
            "Authorization": basic_auth_header(
                settings.gigachat_client_id, settings.gigachat_client_secret
            ),
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }
        with httpx.Client(timeout=self.timeout, verify=self._verify_ssl) as client:
            response = client.post(
                "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
                headers=headers,
                data={"scope": settings.gigachat_scope},
            )
        if response.status_code >= 400:
            raise LLMError(
                f"GigaChat OAuth: HTTP {response.status_code} {response.text[:300]}"
            )
        data = response.json()
        token = data.get("access_token")
        if not token:
            raise LLMError(f"GigaChat OAuth: нет access_token в ответе {str(data)[:300]}")
        self._token = token
        expires_at = data.get("expires_at")
        self._token_expires = (
            float(expires_at) / 1000.0 if expires_at else time.time() + 1500
        )
        return token

    def generate(self, system, messages, *, temperature=None, max_tokens=None) -> str:
        token = self._get_token()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                *[
                    {"role": m["role"], "content": m["content"]}
                    for m in messages
                    if m.get("role") in {"user", "assistant", "system"}
                ],
            ],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        with httpx.Client(timeout=self.timeout, verify=self._verify_ssl) as client:
            response = client.post(
                "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                headers=headers,
                json=payload,
            )
        if response.status_code >= 400:
            raise LLMError(
                f"GigaChat: HTTP {response.status_code} {response.text[:400]}"
            )
        data = response.json()
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"GigaChat: неожиданный ответ {str(data)[:300]}") from exc


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        super().__init__()
        self.model = settings.ollama_model
        self.label = f"Ollama · {self.model}"
        self.base_url = settings.ollama_base_url

    def generate(self, system, messages, *, temperature=None, max_tokens=None) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, *messages],
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        try:
            with httpx.Client(timeout=max(self.timeout, 120)) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama недоступна: {exc}") from exc
        if response.status_code >= 400:
            raise LLMError(f"Ollama: HTTP {response.status_code} {response.text[:300]}")
        data = response.json()
        try:
            return (data["message"]["content"] or "").strip()
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Ollama: неожиданный ответ {str(data)[:300]}") from exc


def _ollama_reachable() -> bool:
    try:
        with httpx.Client(timeout=1.5) as client:
            response = client.get(f"{settings.ollama_base_url}/api/tags")
            return response.status_code == 200
    except Exception:
        return False


def create_llm_client() -> Optional[LLMClient]:
    provider = settings.llm_provider
    if provider in {"extractive", "none", "disabled", "off", "local"}:
        return None

    if provider == "auto":
        candidates = []
        if settings.openai_api_key:
            candidates.append(OpenAIClient)
        if settings.yandex_api_key and settings.yandex_folder_id:
            candidates.append(YandexGPTClient)
        if settings.gigachat_access_token or (
            settings.gigachat_client_id and settings.gigachat_client_secret
        ):
            candidates.append(GigaChatClient)
        for candidate in candidates:
            try:
                return candidate()
            except LLMError as exc:
                logger.warning("LLM %s не настроена: %s", candidate.__name__, exc)
        if _ollama_reachable():
            try:
                return OllamaClient()
            except Exception as exc:
                logger.warning("Ollama недоступна: %s", exc)
        return None

    mapping = {
        "openai": OpenAIClient,
        "yandex": YandexGPTClient,
        "gigachat": GigaChatClient,
        "ollama": OllamaClient,
    }
    client_class = mapping.get(provider)
    if client_class is None:
        logger.warning("Неизвестный LLM_PROVIDER=%s, использую extractive.", provider)
        return None
    try:
        return client_class()
    except LLMError as exc:
        logger.warning("Не удалось создать LLM-клиент %s: %s", provider, exc)
        return None


def describe_llm(client: Optional[LLMClient]) -> dict[str, str | bool]:
    if client is None:
        return {
            "provider": "extractive",
            "label": "Локальный экстрактивный режим",
            "model": "—",
            "generative": False,
        }
    info = client.info()
    info["generative"] = True
    return info
