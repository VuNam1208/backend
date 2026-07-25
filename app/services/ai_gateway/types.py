from __future__ import annotations

from dataclasses import dataclass

from app.schemas import SummaryQuality


@dataclass(frozen=True)
class CompletionRequest:
    system_prompt: str
    user_prompt: str
    quality: SummaryQuality
    mode: str
    target_words: int


@dataclass(frozen=True)
class CompletionResult:
    text: str
    provider: str
    model: str

    @property
    def model_label(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class ProviderError(Exception):
    """Provider-level failure. message must be safe for API clients (no secrets/SDK dumps)."""

    message: str
    status_code: int = 500
    retryable: bool = False

    def __str__(self) -> str:
        return self.message
