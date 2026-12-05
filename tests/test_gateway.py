from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.schemas import TIERS


class FakeProvider:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []

    def complete(self, model, messages, *, max_tokens, temperature):
        self.calls.append(model)
        if self.fail:
            raise ConnectionError("boom")
        return ProviderReply(f"echo:{messages[-1].content}", 1_000_000, 1_000_000)


def test_all_tiers_route_to_own_model_and_cost():
    s = Settings(groq_api_key="x")
    gw = Gateway(FakeProvider(), s)
    for tier in TIERS:
        r = gw.generate(tier, "hi")
        spec = s.tiers[tier]
        assert r.ok and r.text == "echo:hi"
        assert r.model == spec.model
        assert abs(r.cost_usd - (spec.price_in + spec.price_out)) < 1e-9
        assert r.latency_ms >= 0


def test_provider_error_becomes_result():
    gw = Gateway(FakeProvider(fail=True), Settings(groq_api_key="x"))
    r = gw.generate("small", "hi")
    assert not r.ok and "ConnectionError" in r.error and r.text == ""
