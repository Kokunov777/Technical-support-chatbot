"""Пароли, сессии и небольшие security-утилиты."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from typing import Optional

USERNAME_RE = re.compile(r"^[A-Za-zА-Яа-яЁё0-9_.-]{3,32}$")


def hash_password(password: str, *, iterations: int = 260_000) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations
    )
    return f"pbkdf2_sha256${iterations}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt, expected = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt),
            int(iterations),
        )
        return hmac.compare_digest(digest.hex(), expected)
    except (ValueError, TypeError):
        return False


def validate_credentials(username: str, password: str) -> Optional[str]:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        return "Логин: 3–32 символа, буквы, цифры, точка, дефис или подчёркивание."
    if not password or len(password) < 6:
        return "Пароль должен содержать не менее 6 символов."
    if len(password) > 128:
        return "Пароль слишком длинный (максимум 128 символов)."
    return None


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def basic_auth_header(client_id: str, client_secret: str) -> str:
    raw = f"{client_id}:{client_secret}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")
