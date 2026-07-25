from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.schemas import SummaryQuality
from app.services.ai_gateway import AIGateway, CompletionRequest, ProviderError
from app.services.ai_gateway.types import CompletionResult


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "AI_PROVIDER": "openai",
        "AI_FAILOVER_MODE": "off",
        "AI_PROVIDER_COOLDOWN_SECONDS": 180,
        "AI_ROUTE_FAST": "gemini,openai,anthropic",
        "AI_ROUTE_HIGH": "gemini,openai,anthropic",
        "OPENAI_API_KEY": "test-openai",
        "GEMINI_API_KEY": "test-gemini",
        "ANTHROPIC_API_KEY": "test-anthropic",
        "OPENAI_MODEL": "gpt-mini",
        "OPENAI_MODEL_HIGH": "gpt-high",
        "GEMINI_MODEL": "gemini-flash",
        "GEMINI_MODEL_HIGH": "gemini-pro",
        "ANTHROPIC_MODEL": "claude-haiku",
        "ANTHROPIC_MODEL_HIGH": "claude-sonnet",
        "AI_MAX_CONCURRENCY": 2,
        "AI_MAX_OUTPUT_TOKENS": 2048,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_resolve_model_label_gemini_quality_tiers():
    gateway = AIGateway(_settings(AI_PROVIDER="gemini", AI_FAILOVER_MODE="off"))
    assert gateway.resolve_model_label(SummaryQuality.fast) == "gemini:gemini-flash"
    assert gateway.resolve_model_label(SummaryQuality.high) == "gemini:gemini-pro"


def test_resolve_model_label_openai_quality_tiers():
    gateway = AIGateway(_settings(AI_PROVIDER="openai", AI_FAILOVER_MODE="off"))
    assert gateway.resolve_model_label(SummaryQuality.fast) == "openai:gpt-mini"
    assert gateway.resolve_model_label(SummaryQuality.high) == "openai:gpt-high"


def test_resolve_model_label_anthropic_quality_tiers():
    gateway = AIGateway(_settings(AI_PROVIDER="anthropic", AI_FAILOVER_MODE="off"))
    assert gateway.resolve_model_label(SummaryQuality.fast) == "anthropic:claude-haiku"
    assert gateway.resolve_model_label(SummaryQuality.high) == "anthropic:claude-sonnet"


def test_unsupported_provider_raises_safe_error():
    gateway = AIGateway(_settings(AI_PROVIDER="cohere", AI_FAILOVER_MODE="off"))
    with pytest.raises(ProviderError) as exc:
        _ = gateway.active_provider
    assert exc.value.status_code == 500
    assert "API_KEY" not in exc.value.message
    assert "traceback" not in exc.value.message.lower()
    assert "cohere" not in exc.value.message.lower()


@pytest.mark.asyncio
async def test_complete_uses_adapter_for_active_provider():
    gateway = AIGateway(_settings(AI_PROVIDER="openai", AI_FAILOVER_MODE="off"))
    expected = CompletionResult(text="ok", provider="openai", model="gpt-mini")
    gateway._openai.complete = AsyncMock(return_value=expected)  # type: ignore[method-assign]
    gateway._gemini.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("gemini must not be called"),
    )

    result = await gateway.complete(
        CompletionRequest(
            system_prompt="sys",
            user_prompt="user",
            quality=SummaryQuality.fast,
            mode="final_plain",
            target_words=20,
        )
    )
    assert result.text == "ok"
    assert result.model_label == "openai:gpt-mini"
    gateway._openai.complete.assert_awaited_once()
    gateway._gemini.complete.assert_not_awaited()


@pytest.mark.asyncio
async def test_complete_gemini_path():
    gateway = AIGateway(_settings(AI_PROVIDER="gemini", AI_FAILOVER_MODE="off"))
    expected = CompletionResult(text="g", provider="gemini", model="gemini-flash")
    gateway._gemini.complete = AsyncMock(return_value=expected)  # type: ignore[method-assign]
    gateway._openai.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("openai must not be called"),
    )

    result = await gateway.complete(
        CompletionRequest(
            system_prompt="sys",
            user_prompt="user",
            quality=SummaryQuality.fast,
            mode="final",
            target_words=40,
        )
    )
    assert result.provider == "gemini"
    gateway._gemini.complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_mode_prefers_gemini_then_single_call():
    gateway = AIGateway(_settings(AI_FAILOVER_MODE="health"))
    expected = CompletionResult(text="g", provider="gemini", model="gemini-flash")
    gateway._gemini.complete = AsyncMock(return_value=expected)  # type: ignore[method-assign]
    gateway._openai.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("openai must not be called on success"),
    )
    gateway._anthropic.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("anthropic must not be called on success"),
    )

    result = await gateway.complete(
        CompletionRequest(
            system_prompt="sys",
            user_prompt="user",
            quality=SummaryQuality.fast,
            mode="final_plain",
            target_words=10,
        )
    )
    assert result.provider == "gemini"
    gateway._gemini.complete.assert_awaited_once()
    gateway._openai.complete.assert_not_awaited()
    gateway._anthropic.complete.assert_not_awaited()


@pytest.mark.asyncio
async def test_health_retryable_fail_sets_cooldown_without_second_call():
    gateway = AIGateway(
        _settings(AI_FAILOVER_MODE="health", AI_PROVIDER_COOLDOWN_SECONDS=60)
    )
    gateway._gemini.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=ProviderError("busy", 429, retryable=True),
    )
    gateway._openai.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("must not dual-call in same complete"),
    )
    gateway._anthropic.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("must not dual-call in same complete"),
    )

    with pytest.raises(ProviderError) as exc:
        await gateway.complete(
            CompletionRequest(
                system_prompt="sys",
                user_prompt="user",
                quality=SummaryQuality.fast,
                mode="final",
                target_words=10,
            )
        )
    assert exc.value.status_code == 429
    assert "gemini" not in exc.value.message.lower()
    gateway._openai.complete.assert_not_awaited()
    gateway._anthropic.complete.assert_not_awaited()
    assert gateway._health.is_in_cooldown("gemini")


@pytest.mark.asyncio
async def test_health_next_request_uses_openai_after_gemini_cooldown():
    gateway = AIGateway(
        _settings(AI_FAILOVER_MODE="health", AI_PROVIDER_COOLDOWN_SECONDS=60)
    )
    gateway._gemini.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=ProviderError("busy", 429, retryable=True),
    )
    openai_result = CompletionResult(text="o", provider="openai", model="gpt-mini")
    gateway._openai.complete = AsyncMock(return_value=openai_result)  # type: ignore[method-assign]
    gateway._anthropic.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("anthropic should wait until openai cools"),
    )

    with pytest.raises(ProviderError):
        await gateway.complete(
            CompletionRequest(
                system_prompt="sys",
                user_prompt="user",
                quality=SummaryQuality.fast,
                mode="final",
                target_words=10,
            )
        )

    result = await gateway.complete(
        CompletionRequest(
            system_prompt="sys",
            user_prompt="user",
            quality=SummaryQuality.fast,
            mode="final",
            target_words=10,
        )
    )
    assert result.provider == "openai"
    assert gateway._openai.complete.await_count == 1
    gateway._anthropic.complete.assert_not_awaited()


@pytest.mark.asyncio
async def test_health_anthropic_after_gemini_and_openai_cooldown():
    gateway = AIGateway(
        _settings(AI_FAILOVER_MODE="health", AI_PROVIDER_COOLDOWN_SECONDS=60)
    )
    gateway._health._cooldown_until["gemini"] = 10**18
    gateway._health._cooldown_until["openai"] = 10**18
    expected = CompletionResult(
        text="a",
        provider="anthropic",
        model="claude-haiku",
    )
    gateway._anthropic.complete = AsyncMock(return_value=expected)  # type: ignore[method-assign]
    gateway._gemini.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("gemini cooldown — must not call"),
    )
    gateway._openai.complete = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("openai cooldown — must not call"),
    )

    result = await gateway.complete(
        CompletionRequest(
            system_prompt="sys",
            user_prompt="user",
            quality=SummaryQuality.fast,
            mode="final",
            target_words=10,
        )
    )
    assert result.provider == "anthropic"
    assert result.model_label == "anthropic:claude-haiku"
    gateway._anthropic.complete.assert_awaited_once()
    gateway._gemini.complete.assert_not_awaited()
    gateway._openai.complete.assert_not_awaited()


def test_health_skips_anthropic_without_api_key():
    gateway = AIGateway(
        _settings(
            AI_FAILOVER_MODE="health",
            ANTHROPIC_API_KEY="",
            AI_ROUTE_FAST="gemini,openai,anthropic",
        )
    )
    gateway._health._cooldown_until["gemini"] = 10**18
    assert gateway.select_provider(SummaryQuality.fast) == "openai"


def test_health_high_quality_stays_on_openai_model_high():
    gateway = AIGateway(
        _settings(
            AI_FAILOVER_MODE="health",
            AI_ROUTE_FAST="openai",
            AI_ROUTE_HIGH="openai",
        )
    )
    assert gateway.resolve_model_label(SummaryQuality.high) == "openai:gpt-high"
    assert gateway.resolve_model_label(SummaryQuality.fast) == "openai:gpt-mini"


def test_failover_mode_off_ignores_route_and_cooldown():
    gateway = AIGateway(
        _settings(
            AI_PROVIDER="openai",
            AI_FAILOVER_MODE="off",
            AI_ROUTE_FAST="gemini,openai,anthropic",
        )
    )
    # Force gemini cooldown — off mode must still use AI_PROVIDER=openai
    gateway._health._cooldown_until["gemini"] = 10**18
    assert gateway.select_provider(SummaryQuality.fast) == "openai"
