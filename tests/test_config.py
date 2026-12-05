"""Model defaults, environment overrides and per-model pricing (offline)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from neuroroute.config import DEFAULT_MODELS, MODEL_ENV, MODEL_PRICES, Settings, TierSpec, spec_for
from neuroroute.models.gateway import Gateway, ProviderReply, cost_usd

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "small": ("openai/gpt-oss-20b", 0.17, 0.36),
    "medium": ("qwen/qwen3.8-27b", 0.80, 4.00),
    "large": ("openai/gpt-oss-120b", 0.33, 0.71),
}


@pytest.fixture
def no_overrides(monkeypatch):
    for var in MODEL_ENV.values():
        monkeypatch.delenv(var, raising=False)


class Fixed:
    """FIXTURE provider reporting fixed token counts."""

    def __init__(self, tin, tout):
        self.tin, self.tout, self.calls = tin, tout, []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        return ProviderReply("ok", self.tin, self.tout)


def test_defaults_are_three_distinct_priced_models(no_overrides):
    tiers = Settings(groq_api_key="x").tiers
    assert {t: (s.model, s.price_in, s.price_out) for t, s in tiers.items()} == EXPECTED
    assert len({s.model for s in tiers.values()}) == 3 and all(s.priced for s in tiers.values())
    assert DEFAULT_MODELS == {t: m for t, (m, _, _) in EXPECTED.items()}


def test_fresh_process_without_overrides_resolves_defaults():
    env = {k: v for k, v in os.environ.items() if k not in MODEL_ENV.values()}
    code = ("import os; from neuroroute.config import Settings, MODEL_ENV;"
            "[os.environ.pop(v, None) for v in MODEL_ENV.values()];"  # ignore any .env overrides too
            "print(';'.join(f'{t}={s.model}' for t, s in Settings(groq_api_key='x').tiers.items()))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "small=openai/gpt-oss-20b;medium=qwen/qwen3.8-27b;large=openai/gpt-oss-120b"


def test_tokyo_live_trace_cost(no_overrides):
    """The live Tokyo request: 118 input + 59 output tokens on openai/gpt-oss-20b."""
    gw = Gateway(Fixed(118, 59), Settings(groq_api_key="x"))
    r = gw.generate("small", "What is the capital of Japan? Reply in one sentence.")
    assert r.model == "openai/gpt-oss-20b"
    assert r.cost_usd == pytest.approx(0.00004130, abs=5e-11)  # 118*0.17/1e6 + 59*0.36/1e6 = 0.0000413


def test_env_override_moves_a_known_model_and_its_price(monkeypatch, no_overrides):
    monkeypatch.setenv("NR_MEDIUM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("NR_SMALL_MODEL", "qwen/qwen3.8-27b")
    s = Settings(groq_api_key="x")
    assert s.tiers["medium"] == TierSpec("openai/gpt-oss-120b", 0.33, 0.71)
    assert s.tiers["small"] == TierSpec("qwen/qwen3.8-27b", 0.80, 4.00)
    gw = Gateway(Fixed(1_000_000, 1_000_000), s)
    assert gw.generate("medium", "hi").cost_usd == pytest.approx(0.33 + 0.71)  # 120b rates, not medium's default
    assert gw.generate("small", "hi").cost_usd == pytest.approx(0.80 + 4.00)


def test_unknown_custom_model_is_unpriced_not_mispriced(monkeypatch, no_overrides):
    monkeypatch.setenv("NR_LARGE_MODEL", "example/custom-model")
    s = Settings(groq_api_key="x")
    spec = s.tiers["large"]
    assert spec.model == "example/custom-model" and not spec.priced
    assert (spec.price_in, spec.price_out) == (None, None)
    r = Gateway(Fixed(500, 500), s).generate("large", "hi")
    assert r.ok and r.model == "example/custom-model" and (r.input_tokens, r.output_tokens) == (500, 500)
    assert r.cost_usd is None  # unknown, never a fake $0


def test_blank_override_falls_back_to_default(monkeypatch, no_overrides):
    monkeypatch.setenv("NR_SMALL_MODEL", "")
    assert Settings(groq_api_key="x").tiers["small"].model == "openai/gpt-oss-20b"


def test_price_table_and_explicit_specs():
    assert MODEL_PRICES == {m: (i, o) for m, i, o in EXPECTED.values()}
    assert spec_for("openai/gpt-oss-20b") == TierSpec("openai/gpt-oss-20b", 0.17, 0.36)
    explicit = TierSpec("test-model", 1.0, 2.0)  # tests and callers may still set rates directly
    assert explicit.priced and cost_usd(explicit, 1_000_000, 1_000_000) == pytest.approx(3.0)
