from __future__ import annotations

from typing import Protocol

from app.services.ai_gateway.types import CompletionRequest, CompletionResult


class ProviderAdapter(Protocol):
    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        """Run one completion against this provider."""
