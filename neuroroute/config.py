"""Provider settings and model IDs. Everything overridable via env / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class TierSpec:
    model: str
    # USD per 1M tokens, used only for cost ESTIMATES. None = rates unknown
    # (a custom model not in MODEL_PRICES): the call is recorded as unpriced, $0.
    price_in: float | None = None
    price_out: float | None = None

    @property
    def priced(self) -> bool:
        return self.price_in is not None and self.price_out is not None


# Default model per tier; NR_SMALL_MODEL / NR_MEDIUM_MODEL / NR_LARGE_MODEL override.
DEFAULT_MODELS = {
    "small": "openai/gpt-oss-20b",
    "medium": "qwen/qwen3.8-27b",
    "large": "openai/gpt-oss-120b",
}
MODEL_ENV = {"small": "NR_SMALL_MODEL", "medium": "NR_MEDIUM_MODEL", "large": "NR_LARGE_MODEL"}

# List prices in USD per 1M tokens (input, output), keyed by MODEL ID, not tier, so
# a known model keeps its own rates whichever tier it is assigned to.
# Source: https://console.groq.com/docs/models (rates supplied 2026-12-02). Update
# here when Groq changes pricing; add a model here to price a custom override.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


def spec_for(model: str) -> TierSpec:
    """TierSpec for a model ID, priced from MODEL_PRICES (unpriced if unknown)."""
    price_in, price_out = MODEL_PRICES.get(model, (None, None))
    return TierSpec(model, price_in, price_out)


def _tiers_from_env() -> dict[str, TierSpec]:
    return {tier: spec_for(os.getenv(MODEL_ENV[tier]) or DEFAULT_MODELS[tier]) for tier in DEFAULT_MODELS}


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("NR_GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    )
    timeout_s: float = field(default_factory=lambda: float(os.getenv("NR_TIMEOUT_S", "30")))
    tiers: dict[str, TierSpec] = field(default_factory=_tiers_from_env)


def get_settings() -> Settings:
    return Settings()
