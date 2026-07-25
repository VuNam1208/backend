from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from app.config import Settings
from app.schemas import SummaryQuality
from app.services.ai_gateway.types import (
    CompletionRequest,
    CompletionResult,
    ProviderError,
)


class GeminiAdapter:
    name = "gemini"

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

    def resolve_model(self, quality: SummaryQuality) -> str:
        if quality == SummaryQuality.high:
            return self._settings.gemini_model_high
        return self._settings.gemini_model

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        if not self._settings.gemini_api_key:
            raise ProviderError("AI service is not configured.", 500, retryable=False)

        model = self.resolve_model(request.quality)
        try:
            async with self._semaphore:
                await self._wait_for_rate_limit(self.name)
                text = await asyncio.to_thread(
                    self._complete_sync,
                    model=model,
                    system_prompt=request.system_prompt,
                    user_prompt=request.user_prompt,
                    target_words=request.target_words,
                )
        except ProviderError:
            raise
        except Exception as error:
            status_code = getattr(error, "status_code", None) or getattr(
                error,
                "code",
                None,
            )
            if isinstance(status_code, int) and status_code in {429, 502, 503, 504}:
                raise ProviderError(
                    "The AI service is temporarily unavailable. Please try again shortly.",
                    status_code if status_code != 503 else 502,
                    retryable=True,
                ) from error
            raise ProviderError(
                "The AI service failed. Please try again.",
                502,
                retryable=True,
            ) from error

        if not text:
            raise ProviderError(
                "The AI service returned an empty response.",
                502,
                retryable=True,
            )

        return CompletionResult(text=text, provider=self.name, model=model)

    def _complete_sync(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        target_words: int,
    ) -> str:
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise ProviderError(
                "AI service is not configured.",
                500,
                retryable=False,
            ) from error

        client = genai.Client(api_key=self._settings.gemini_api_key)
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=_output_token_budget(
                        target_words,
                        self._settings.ai_max_output_tokens,
                    ),
                ),
            )
            return (getattr(response, "text", "") or "").strip()
        finally:
            client.close()


def _output_token_budget(target_words: int, max_output_tokens: int) -> int:
    ratio = 2.2
    if target_words <= 0:
        return min(max_output_tokens, 512)
    requested = max(1024, round(target_words * ratio))
    return max(512, min(max_output_tokens, requested))
