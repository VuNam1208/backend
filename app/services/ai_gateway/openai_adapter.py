from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from openai import AsyncOpenAI, APIError, APITimeoutError, RateLimitError

from app.config import Settings
from app.schemas import SummaryQuality
from app.services.ai_gateway.types import (
    CompletionRequest,
    CompletionResult,
    ProviderError,
)


class OpenAIAdapter:
    name = "openai"

    def __init__(
        self,
        settings: Settings,
        *,
        semaphore: asyncio.Semaphore,
        wait_for_rate_limit: Callable[[str], Awaitable[None]],
    ) -> None:
        self._settings = settings
        self._semaphore = semaphore
        self._wait_for_rate_limit = wait_for_rate_limit
        self._client: AsyncOpenAI | None = None

    def resolve_model(self, quality: SummaryQuality) -> str:
        if quality == SummaryQuality.high:
            return self._settings.openai_model_high
        return self._settings.openai_model

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        if not self._settings.openai_api_key:
            raise ProviderError("AI service is not configured.", 500, retryable=False)

        model = self.resolve_model(request.quality)
        try:
            async with self._semaphore:
                await self._wait_for_rate_limit(self.name)
                response = await self._openai_client.responses.create(
                    model=model,
                    input=[
                        {"role": "system", "content": request.system_prompt},
                        {"role": "user", "content": request.user_prompt},
                    ],
                    max_output_tokens=_output_token_budget(
                        request.target_words,
                        self._settings.ai_max_output_tokens,
                    ),
                )
        except RateLimitError as error:
            raise ProviderError(
                "The AI service is busy. Please try again shortly.",
                429,
                retryable=True,
            ) from error
        except APITimeoutError as error:
            raise ProviderError(
                "The AI service timed out. Please try again.",
                504,
                retryable=True,
            ) from error
        except APIError as error:
            raise ProviderError(
                "The AI service failed. Please try again.",
                502,
                retryable=True,
            ) from error

        text = (getattr(response, "output_text", None) or "").strip()
        if not text:
            raise ProviderError(
                "The AI service returned an empty response.",
                502,
                retryable=True,
            )

        return CompletionResult(text=text, provider=self.name, model=model)

    @property
    def _openai_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._settings.openai_api_key,
                timeout=self._settings.request_timeout_seconds,
            )
        return self._client


def _output_token_budget(target_words: int, max_output_tokens: int) -> int:
    ratio = 2.2
    if target_words <= 0:
        return min(max_output_tokens, 512)
    requested = max(1024, round(target_words * ratio))
    return max(512, min(max_output_tokens, requested))
