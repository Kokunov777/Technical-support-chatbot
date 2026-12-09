"""Pydantic-схемы API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class ChatCreateRequest(BaseModel):
    title: Optional[str] = Field(default="Новый диалог", max_length=120)


class ChatRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ChatMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    use_rag: bool = True
    top_k: Optional[int] = Field(default=None, ge=1, le=10)


class FeedbackRequest(BaseModel):
    value: Literal[-1, 0, 1]


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
