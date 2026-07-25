from __future__ import annotations

import asyncio
import logging

from app.config import Settings
from app.schemas import SummaryQuality
from app.services.ai_gateway.anthropic_adapter import AnthropicAdapter
from app.services.ai_gateway.gemini_adapter import GeminiAdapter
from app.services.ai_gateway.health import ProviderHealthStore
from app.services.ai_gateway.openai_adapter import OpenAIAdapter
from app.services.ai_gateway.types import (
    CompletionRequest,
    CompletionResult,
    ProviderError,
)

SUPPORTED_PROVIDERS = frozenset({"openai", "gemini", "anthropic"})
logger = logging.getLogger("text_summarizer.ai_gateway")


class AIGateway:
    """AI completions entry: health routing (max one provider call per complete)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._semaphore = asyncio.Semaphore(max(1, settings.ai_max_concurrency))
        self._rate_limit_lock = asyncio.Lock()
        self._last_request_at: dict[str, float] = {}
        self._health = ProviderHealthStore(settings.ai_provider_cooldown_seconds)
        self._openai = OpenAIAdapter(
            settings,
            semaphore=self._semaphore,
            wait_for_rate_limit=self._wait_for_provider_rate_limit,
        )
        self._gemini = GeminiAdapter(
            settings,
            semaphore=self._semaphore,
            wait_for_rate_limit=self._wait_for_provider_rate_limit,
        )
        self._anthropic = AnthropicAdapter(
            settings,
            semaphore=self._semaphore,
            wait_for_rate_limit=self._wait_for_provider_rate_limit,
        )
        self._adapters = {
            "openai": self._openai,
            "gemini": self._gemini,
            "anthropic": self._anthropic,
        }

    @property
    def active_provider(self) -> str:
        """Provider that would be used for a fast-tier call right now."""
        return self.select_provider(SummaryQuality.fast)

    def select_provider(self, quality: SummaryQuality) -> str:
        mode = self._settings.normalized_failover_mode
        if mode == "off":
            return self._single_provider_from_settings()

        route = self._settings.provider_route(
            high_quality=quality == SummaryQuality.high,
        )
        if not route:
            return self._single_provider_from_settings()

        skipped_cooldown = False
        for provider in route:
            if provider not in SUPPORTED_PROVIDERS:
                continue
            if not self._settings.has_provider_credentials(provider):
                continue
            if self._health.is_in_cooldown(provider):
                skipped_cooldown = True
                logger.warning("AI provider skipped (internal) reason=cooldown")
                continue
            return provider

        if skipped_cooldown:
            raise ProviderError(
                "The AI service is temporarily unavailable. Please try again shortly.",
                503,
                retryable=True,
            )
        raise ProviderError(
            "AI service is not configured.",
            500,
            retryable=False,
        )

    def resolve_model_label(self, quality: SummaryQuality) -> str:
        provider = self.select_provider(quality)
        return self._model_label_for(provider, quality)

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        provider = self.select_provider(request.quality)
        adapter = self._adapters[provider]
        try:
            return await adapter.complete(request)
        except ProviderError as error:
            if error.retryable:
                await self._health.mark_cooldown(
                    provider,
                    status_code=error.status_code,
                )
            raise

    def _single_provider_from_settings(self) -> str:
        provider = self._settings.normalized_ai_provider
        if provider not in SUPPORTED_PROVIDERS:
            raise ProviderError(
                "AI service is not configured.",
                500,
                retryable=False,
            )
        if not self._settings.has_provider_credentials(provider):
            raise ProviderError(
                "AI service is not configured.",
                500,
                retryable=False,
            )
        return provider

    def _model_label_for(self, provider: str, quality: SummaryQuality) -> str:
        adapter = self._adapters[provider]
        return f"{provider}:{adapter.resolve_model(quality)}"

    async def _wait_for_provider_rate_limit(self, provider: str) -> None:
        interval = self._min_request_interval(provider)
        if interval <= 0:
            return

        async with self._rate_limit_lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            last_request_at = self._last_request_at.get(provider, 0.0)
            wait_seconds = last_request_at + interval - now
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)
            self._last_request_at[provider] = loop.time()

    def _min_request_interval(self, provider: str) -> float:
        if provider == "gemini":
            return max(0.0, self._settings.gemini_min_request_interval_seconds)
        if provider == "openai":
            return max(0.0, self._settings.openai_min_request_interval_seconds)
        if provider == "anthropic":
            return max(0.0, self._settings.anthropic_min_request_interval_seconds)
        return 0.0
