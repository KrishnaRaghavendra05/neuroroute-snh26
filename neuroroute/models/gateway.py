"""Common interface for small, medium, and large tiers.

Router/executor only talk to Gateway.generate(tier, messages). Providers are
swappable (Groq now, others later, FakeProvider in tests).
"""
from __future__ import annotations

import time
from typing import Protocol

from neuroroute.config import Settings, TierSpec, get_settings
from neuroroute.schemas import CostUnknown, Message, ModelResult, Tier, UsageField


class ProviderReply:
    """A provider's answer. A token count of None means the provider did not
    supply it (absent or null usage), which is not the same as an explicit 0.
    finish_reason is the provider's own stop reason when it gives one ("stop",
    "length", ...); None = not reported (older fixtures and providers).
    reasoning_tokens is the provider-reported count of hidden reasoning tokens
    (part of output_tokens) when it reports one; the reasoning TEXT is never kept."""

    __slots__ = ("text", "input_tokens", "output_tokens", "finish_reason", "reasoning_tokens")

    def __init__(self, text: str, input_tokens: int | None = 0, output_tokens: int | None = 0,
                 finish_reason: str | None = None, reasoning_tokens: int | None = None):
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.finish_reason = finish_reason
        self.reasoning_tokens = reasoning_tokens


BOTH_COUNTS: tuple[UsageField, ...] = ("input_tokens", "output_tokens")


def supplied_count(value) -> int | None:
    """A usable reported token count (a non-negative int), else None (not supplied)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class Provider(Protocol):
    def complete(
        self, model: str, messages: list[Message], *, max_tokens: int, temperature: float
    ) -> ProviderReply: ...


def cost_usd(spec: TierSpec, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated USD from the model's configured list rates. None = unknown: the
    model is unpriced (no rates configured), which is never the same as $0."""
    if not spec.priced:
        return None
    return (input_tokens * spec.price_in + output_tokens * spec.price_out) / 1_000_000


def estimate_cost(spec: TierSpec, input_tokens: int, output_tokens: int,
                  missing: tuple[UsageField, ...] | list[UsageField] = ()) -> tuple[float | None, CostUnknown | None]:
    """(cost, why unknown) for one attempted call. `missing` names the token counts
    the provider did not supply (their values here are placeholders).
    Unpriced model -> unknown, missing_rates. A missing count whose rate is nonzero
    -> unknown, missing_usage: a partial charge is never shown as the call's cost.
    A missing count whose rate is explicitly zero costs nothing, so it is known."""
    if not spec.priced:
        return None, "missing_rates"
    rate = {"input_tokens": spec.price_in, "output_tokens": spec.price_out}
    if any(rate[f] != 0 for f in missing):
        return None, "missing_usage"
    return cost_usd(spec, input_tokens, output_tokens), None


def failed_call_cost(spec: TierSpec) -> tuple[float | None, CostUnknown | None]:
    """(cost, why unknown) for an attempted call that raised before reporting any
    usage: unknown unless the model's rates are both explicitly zero. The provider
    may have processed (and billed) tokens it never reported."""
    return estimate_cost(spec, 0, 0, BOTH_COUNTS)


class Gateway:
    def __init__(self, provider: Provider, settings: Settings | None = None):
        self.provider = provider
        self.settings = settings or get_settings()

    def spec(self, tier: Tier) -> TierSpec:
        return self.settings.tiers[tier]

    def generate(
        self,
        tier: Tier,
        messages: list[Message] | str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> ModelResult:
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        spec = self.spec(tier)
        t0 = time.perf_counter()
        try:
            r = self.provider.complete(
                spec.model, messages, max_tokens=max_tokens, temperature=temperature
            )
        except Exception as e:  # provider errors become data, executor decides
            cost, why = failed_call_cost(spec)
            failure = getattr(e, "failure", None)  # sanitized diagnostics (models.provider_errors)
            if failure is not None:
                failure = failure.model_copy(update={"model": failure.model or spec.model,
                                                     "max_tokens": failure.max_tokens or max_tokens})
            return ModelResult(
                provider_error=failure,
                tier=tier,
                model=spec.model,
                text="",
                latency_ms=(time.perf_counter() - t0) * 1000,
                cost_usd=cost,
                cost_unknown_reason=why,
                usage_missing=list(BOTH_COUNTS),
                error=f"{type(e).__name__}: {e}",
            )
        # Keep every count the provider supplied; record which ones it did not.
        counts = {"input_tokens": supplied_count(r.input_tokens), "output_tokens": supplied_count(r.output_tokens)}
        missing = [f for f in BOTH_COUNTS if counts[f] is None]
        tin, tout = counts["input_tokens"] or 0, counts["output_tokens"] or 0
        cost, why = estimate_cost(spec, tin, tout, missing)
        finish = getattr(r, "finish_reason", None)  # duck-typed replies may not carry it
        return ModelResult(
            tier=tier,
            model=spec.model,
            text=r.text,
            latency_ms=(time.perf_counter() - t0) * 1000,
            input_tokens=tin,
            output_tokens=tout,
            usage_missing=missing,
            cost_usd=cost,
            cost_unknown_reason=why,
            finish_reason=finish if isinstance(finish, str) and finish else None,
            reasoning_tokens=supplied_count(getattr(r, "reasoning_tokens", None)),
        )


def default_gateway() -> Gateway:
    from neuroroute.models.groq_provider import GroqProvider

    s = get_settings()
    return Gateway(GroqProvider(s), s)
