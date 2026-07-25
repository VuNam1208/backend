from __future__ import annotations

import asyncio
import logging
import time

logger = logging.getLogger("text_summarizer.ai_gateway.health")


class ProviderHealthStore:
    """In-process provider cooldown. Server logs only — never expose to API clients."""

    def __init__(self, cooldown_seconds: float) -> None:
        self._cooldown_seconds = max(0.0, cooldown_seconds)
        self._cooldown_until: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def is_in_cooldown(self, provider: str) -> bool:
        until = self._cooldown_until.get(provider)
        if until is None:
            return False
        if time.monotonic() >= until:
            return False
        return True

    async def mark_cooldown(self, provider: str, *, status_code: int) -> None:
        if self._cooldown_seconds <= 0:
            return
        async with self._lock:
            self._cooldown_until[provider] = time.monotonic() + self._cooldown_seconds
        logger.warning(
            "AI provider entered cooldown (internal) status=%s duration_s=%s",
            status_code,
            int(self._cooldown_seconds),
        )

    async def clear(self, provider: str) -> None:
        async with self._lock:
            self._cooldown_until.pop(provider, None)
