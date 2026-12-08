"""Knowledge-aware Live Ask scenarios: 50+ fresh synthetic questions through the real estimator, planner,
executor, confidence check, calculator and trusted references, with SCRIPTED provider replies.

No reply here comes from a model, and no question comes from an evaluation set. The scripted provider tells the
three call types apart by their system prompt: the drafter, the independent answerer (neuroroute.factcheck,
which never sees the draft) and the verifier. Each scenario states what the reliable profile must do; standard
and optimized controls show that the production defaults are unchanged."""
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

from neuroroute import factcheck
from neuroroute.api import TOOLS, app, get_gateway_provider
from neuroroute.config import Settings, spec_for
from neuroroute.estimator import estimate
from neuroroute.executor import execute
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.models.provider_errors import ProviderError, classify
from neuroroute.planning import Policies, plan_request

SMALL, MEDIUM, LARGE = "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"
S = Settings(groq_api_key="offline-fixture",
             tiers={"small": spec_for(SMALL), "medium": spec_for(MEDIUM), "large": spec_for(LARGE)})
OPT = dict(truncation_retry="same_model_larger_cap", medium_drafter="price_dominant", token_policy="adaptive_first_call")
PROFILES = {
    "standard": Policies(),
    "optimized": Policies(**OPT),
    "reliable": Policies(**OPT, fact_policy="knowledge_checks", completion_policy="deterministic"),
    "knowledge_only": Policies(**OPT, fact_policy="knowledge_checks"),   # reliable minus deterministic completion
}
VERIFIER_PREFIX = "You check another model's draft"


def ind(answer, certain=True):
    return f'{{"answer": "{answer}", "certain": {"true" if certain else "false"}}}'


class Scripted:
    """FIXTURE provider. drafts/independent/verdicts are queues; an Exception item is raised."""

    def __init__(self, drafts=(), independent=(), verdicts=()):
        self.q = {"draft": list(drafts), "independent": list(independent), "verify": list(verdicts)}
        self.calls: list[tuple[str, str]] = []

    def complete(self, model, messages, *, max_tokens, temperature):
        system = messages[0].content
        kind = ("independent" if system in (factcheck.INDEPENDENT_SYSTEM, factcheck.INDEPENDENT_PARTS_SYSTEM) else
                "verify" if system.startswith(VERIFIER_PREFIX) else "draft")
        if kind == "independent":
            assert "draft" not in messages[-1].content.lower()  # the independent answerer never sees the draft
        self.calls.append((kind, model))
        if not self.q[kind]:
            raise AssertionError(f"unexpected {kind} call to {model}")
        item = self.q[kind].pop(0)
        if isinstance(item, Exception):
            raise item
        return ProviderReply(item, 40, 12, "stop")


def run(q, profile="reliable", prov=None, budget_calls=None):
    est = estimate(q)
    plan = plan_request(est, "auto", lambda t: S.tiers[t], PROFILES[profile])
    if budget_calls is not None:
        plan = plan.model_copy(update={"budget": plan.budget.model_copy(update={"max_model_calls": budget_calls})})
    prov = prov or Scripted()
    t = execute(Gateway(prov, S), q, plan, tools=TOOLS, estimate=est)
    return t, prov


def kinds(prov):
    return [k for k, _ in prov.calls]


@dataclass
class Case:
    id: str
    q: str
    profile: str = "reliable"
    drafts: tuple = ()
    independent: tuple = ()
    status: str = "complete"
    calls: tuple = ()                  # expected call kinds, in order
    evidence: str | None = None
    answer_has: str | None = None
    answer_lacks: str | None = None
    zero_call: bool = False
    clarification: str | None = None   # expected Clarification.code
    reason_has: str | None = None
    extra: dict = field(default_factory=dict)


CASES = [
    # ---- chemical elements: Fe -> scripted "Copper." must never be released under reliable -------------------
    Case("fe_reliable_zero_call", "Which element has the symbol Fe?", drafts=("Copper.",), zero_call=True,
         evidence="retrieved_evidence", answer_has="Iron", answer_lacks="Copper"),
    Case("fe_knowledge_copper_withheld", "Which element has the symbol Fe?", "knowledge_only",
         drafts=("Copper.", "Copper.", "Copper."), status="!complete", answer_lacks="Copper",
         reason_has="contradicts the trusted reference"),
    Case("fe_knowledge_regenerated_to_iron", "Which element has the symbol Fe?", "knowledge_only",
         drafts=("Copper.", "Iron (Fe) is element 26."), calls=("draft", "draft"), evidence="retrieved_evidence",
         answer_has="Iron"),
    Case("fe_knowledge_iron_first_try", "Which element has the symbol Fe?", "knowledge_only", drafts=("Iron.",),
         calls=("draft",), evidence="retrieved_evidence", answer_has="Iron"),
    Case("fe_standard_unchanged", "Which element has the symbol Fe?", "standard", drafts=("Copper.",),
         calls=("draft",), evidence="unverified_model_knowledge", answer_has="Copper"),
    Case("fe_optimized_unchanged", "Which element has the symbol Fe?", "optimized", drafts=("Copper.",),
         calls=("draft",), evidence="unverified_model_knowledge", answer_has="Copper"),
    Case("inverse_symbol_of_iron", "What is the chemical symbol for iron?", drafts=("Cu",), zero_call=True,
         answer_has="Fe", answer_lacks="Cu"),
    Case("inverse_knowledge_wrong_symbol", "What is the chemical symbol for iron?", "knowledge_only",
         drafts=("The symbol for iron is Cu.", "The symbol for iron is Cu.", "The symbol for iron is Cu."),
         status="!complete", reason_has="contradicts the trusted reference"),
    Case("control_copper", "Which element has the symbol Cu?", zero_call=True, answer_has="Copper"),
    Case("control_gold_by_number", "Which element has atomic number 79?", zero_call=True, answer_has="Gold"),
    Case("control_oxygen_number", "What is the atomic number of oxygen?", zero_call=True, answer_has="8"),
    Case("control_potassium_symbol", "What is the symbol of potassium?", zero_call=True, answer_has="K"),
    Case("control_sodium_symbol", "What is the chemical symbol for sodium?", zero_call=True, answer_has="Na"),
    Case("normalised_symbol_uses_model", "Which element has the symbol fe?", drafts=("Iron.",), calls=("draft",),
         evidence="retrieved_evidence", reason_has="assumes"),
    Case("unsupported_symbol_conflict", "Which element has the symbol Qz?", drafts=("Qz is quartzium.",),
         independent=(ind("no such element"),), calls=("draft", "independent"), status="failed",
         reason_has="independent check conflict"),
    Case("unsupported_symbol_unsure", "Which element has the symbol Zz?", drafts=("Zz is zirconium.",),
         independent=(ind("unknown", False),), calls=("draft", "independent"), status="failed",
         reason_has="independent check unsupported"),
    Case("ambiguous_formula", "What element is CO?", status="needs_clarification", clarification="ambiguous_reference"),
    # ---- unit conversions ------------------------------------------------------------------------------------
    Case("miles_to_km", "How many kilometers are in 5 miles?", zero_call=True, answer_has="8.04672"),
    Case("celsius_to_fahrenheit", "Convert 100 °C to Fahrenheit", zero_call=True, answer_has="212"),
    Case("fahrenheit_to_celsius", "Convert 98.6 °F to Celsius", zero_call=True, answer_has="37"),
    Case("kg_to_lb_approx", "Convert 10 kilograms to pounds", zero_call=True, answer_has="≈ 22.0462"),
    Case("feet_to_meters", "How many meters are in 3 feet?", zero_call=True, answer_has="0.9144"),
    Case("bare_gallon_assumption", "Convert 2 gallons to liters", drafts=("About 7.57 liters (U.S. gallons).",),
         calls=("draft",), evidence="retrieved_evidence", reason_has="U.S. gallon"),
    Case("ambiguous_ton", "Convert 3 tons to kilograms", status="needs_clarification",
         clarification="ambiguous_reference"),
    Case("ambiguous_ounce", "Convert 4 ounces to liters", status="needs_clarification",
         clarification="ambiguous_reference"),
    Case("incompatible_units", "Convert 5 kilograms to meters",
         drafts=("Kilograms measure mass and meters measure length, so they cannot be converted.",),
         calls=("draft",)),                                         # computable: no cross-check call
    Case("wrong_conversion_regenerated", "How many kilometers are in 5 miles?", "knowledge_only",
         drafts=("5 miles is 9.2 km.", "5 miles is 8.05 km."), calls=("draft", "draft"),
         evidence="retrieved_evidence", answer_has="8.05"),
    # ---- historical recall, stable facts, named entities (independent cross-check) ---------------------------
    Case("history_agree", "In what year did the Berlin Wall fall?", drafts=("It fell in 1989.",),
         independent=(ind("1989"),), calls=("draft", "independent"), evidence="model_cross_check"),
    Case("history_wrong_year", "In what year did the Berlin Wall fall?", drafts=("It fell in 1991.",),
         independent=(ind("1989"),), calls=("draft", "independent"), status="failed",
         reason_has="independent check conflict"),
    Case("entity_agree", "Who painted the ceiling of the Sistine Chapel?", drafts=("Michelangelo painted it.",),
         independent=(ind("Michelangelo"),), calls=("draft", "independent"), evidence="model_cross_check"),
    Case("confidently_wrong", "Which planet is closest to the Sun?",
         drafts=("Venus is the closest planet to the Sun.",), independent=(ind("Mercury"),),
         calls=("draft", "independent"), status="failed"),
    Case("unsupported_certainty", "Who wrote the novel Persuasion?", drafts=("Jane Austen.",),
         independent=(ind("not sure", False),), calls=("draft", "independent"), status="failed",
         reason_has="unsupported"),
    Case("partial_overlap_inconclusive", "What is the tallest mountain on Earth?",
         drafts=("Mount Everest or K2, in the Himalayas.",), independent=(ind("Everest (Chomolungma)"),),
         calls=("draft", "independent"), status="failed", evidence="insufficient_information",
         reason_has="required independent check inconclusive"),
    Case("number_agree", "How many bones are in the adult human body?", drafts=("An adult human has 206 bones.",),
         independent=(ind("206"),), calls=("draft", "independent"), evidence="model_cross_check"),
    Case("number_wrong", "How many bones are in the adult human body?", drafts=("An adult human has 212 bones.",),
         independent=(ind("206"),), calls=("draft", "independent"), status="failed"),
    Case("number_words", "How many legs does a spider have?", drafts=("A spider has eight legs.",),
         independent=(ind("8"),), calls=("draft", "independent"), evidence="model_cross_check"),
    Case("conflicting_providers", "Which river flows through Vienna?", drafts=("The Rhine flows through Vienna.",),
         independent=(ind("The Danube"),), calls=("draft", "independent"), status="failed"),
    Case("malformed_independent", "What is the capital of Australia?", drafts=("Canberra is the capital.",),
         independent=("Canberra",), calls=("draft", "independent"), status="failed",
         evidence="insufficient_information", reason_has="required independent check malformed"),
    Case("independent_provider_error", "What is the capital of Australia?", drafts=("Canberra is the capital.",),
         independent=(ProviderError(classify(status=429, body={"error": {"message": "Rate limit reached"}})),),
         calls=("draft", "independent"), status="failed", evidence="insufficient_information",
         reason_has="rate_limit"),
    Case("optimized_no_cross_check", "In what year did the Berlin Wall fall?", "optimized",
         drafts=("It fell in 1991.",), calls=("draft",), answer_has="1991"),
    # ---- current, external and ambiguous ---------------------------------------------------------------------
    Case("current_info", "Who is the current CEO of Tesla?", drafts=("As of my information, Elon Musk.",),
         calls=("draft",), reason_has="time-sensitive"),
    Case("external_live_data", "What is the weather in Oslo right now?",
         drafts=("I cannot access live weather data.",), calls=("draft",)),
    Case("ambiguous_role", "Who is the prime minister?", status="needs_clarification", clarification="ambiguous_entity"),
    Case("ambiguous_capital", "What is the capital?", status="needs_clarification"),
    Case("ambiguous_role_optimized", "Who is the prime minister?", "optimized", drafts=("It depends on the country.",),
         calls=("draft",)),
    # ---- deterministic tool-only completion --------------------------------------------------------------------
    Case("times_words", "What is 125 times 8?", zero_call=True, answer_has="= 1000", evidence="tool_evidence"),
    Case("percent_of", "What is 18% of 250?", zero_call=True, answer_has="= 45"),
    Case("squared", "What is 12 squared?", zero_call=True, answer_has="144"),
    Case("symbolic_expression", "Compute 734 * 19", zero_call=True, answer_has="13946"),
    Case("parenthesised", "Calculate (12 + 8) * 3", zero_call=True, answer_has="60"),
    Case("repeating_decimal", "What is 7 divided by 3?", zero_call=True, answer_has="≈ 2.3333333333"),
    Case("range_count", "How many integers from 1 to 300 inclusive are divisible by 4 or 6?", zero_call=True,
         answer_has="100"),
    Case("digit_count", "How many integers from 1 to 99 inclusive contain the digit 7?", zero_call=True,
         answer_has="19"),
    Case("money_total", "Pencils cost $0.75 each. Maya buys 12 pencils. What is the total cost?", zero_call=True,
         answer_has="$9"),
    Case("money_discount", "A shirt costs $40 and is discounted by 25%. What is the sale price?", zero_call=True,
         answer_has="$30"),
    Case("explanation_requested", "What is 125 times 8? Explain your steps.",
         drafts=("125 × 8 = 1000, because 125 × 8 = 1000 (8 eighths of 1000).",), calls=("draft",),
         reason_has="long-form answer was asked for"),
    # Compound (evidence coverage, 2026-12-07): the calculator backs part 1 only; the factual part 2 needs the
    # independent check's agreement for that part (the calculator result never validates it).
    Case("multi_part", "What is 125 times 8, and who invented the abacus?",
         drafts=("125 × 8 = 1000. The abacus was first used in ancient Mesopotamia.",),
         independent=(ind("ancient Mesopotamia"),), calls=("draft", "independent"), evidence="partial_evidence"),
    # Evidence coverage: the calculator answers part 1 and its result settles the comparison: zero calls.
    Case("embedded_expression", "What is 734 * 19 and is it more than 10000?", calls=(), zero_call=True,
         evidence="tool_evidence"),
    Case("high_risk_never_deterministic", "Is it safe to take 3000 mg of acetaminophen a day?",
         drafts=("Up to 3000 mg a day is a common limit for adults; check with a clinician.",),
         calls=("draft", "verify"), extra={"verdicts": ('{"verdict": "supported", "reason": "consistent"}',)}),
    Case("standard_arithmetic_uses_model", "What is 125 times 8?", "standard", drafts=("125 times 8 is 1000.",),
         calls=("draft",)),
    # ---- no extra calls where none are needed --------------------------------------------------------------------
    Case("arithmetic_no_cross_check", "What is 734 * 19?", "knowledge_only", drafts=("734 × 19 = 13,946.",),
         calls=("draft",), evidence="tool_evidence"),
    Case("supplied_context_no_cross_check", "What does the function len([1, 2, 3]) return?",
         drafts=("It returns 3.",), calls=("draft",)),
    Case("creative_no_cross_check", "Write a short poem about rain.", drafts=("Rain on the roof, soft and slow.",),
         calls=("draft",)),
    Case("explanation_no_cross_check", "Why do leaves change colour in autumn?",
         drafts=("Chlorophyll breaks down, revealing other pigments.",), calls=("draft",)),
]


@pytest.mark.parametrize("c", CASES, ids=[c.id for c in CASES])
def test_scenario(c):
    prov = Scripted(c.drafts, c.independent, c.extra.get("verdicts", ()))
    t, prov = run(c.q, c.profile, prov)
    if c.status.startswith("!"):
        assert t.status != c.status[1:], (t.status, t.answer)
    else:
        assert t.status == c.status, (t.status, t.stop_reason, t.assessment)
    if c.zero_call:
        assert prov.calls == [] and t.completion is not None and t.answer == t.completion.answer
        assert t.total_cost_usd == 0 and sum(s.output_tokens for s in t.steps) == 0
        assert all(s.status == "skipped" for s in t.steps if s.step.kind in ("model", "verify"))
        assert t.completion.validation and t.assessment.decision == "accept"
    else:
        assert tuple(kinds(prov)) == c.calls or (c.status.startswith("!") and kinds(prov)), kinds(prov)
    if c.evidence:
        assert t.assessment.evidence == c.evidence
    if c.answer_has:
        assert c.answer_has in t.answer
    if c.answer_lacks:
        assert c.answer_lacks not in t.answer
    if c.clarification:
        assert t.clarification.code == c.clarification and t.clarification.question
    if c.status == "needs_clarification":
        assert prov.calls == [] and t.answer == ""
    if c.reason_has:
        text = " ".join((t.assessment.reasons if t.assessment else []) + [t.stop_reason or "", t.completion_note or ""])
        assert c.reason_has in text, text
    if t.budget is not None:
        assert t.budget.model_calls_used <= t.budget.limits.max_model_calls


def test_there_are_at_least_fifty_scenarios():
    assert len(CASES) >= 50 and len({c.q for c in CASES}) >= 45


def test_agreement_is_never_described_as_source_backed():
    t, _ = run("In what year did the Berlin Wall fall?", prov=Scripted(("It fell in 1989.",), (ind("1989"),)))
    assert t.assessment.evidence == "model_cross_check"
    assert any("secondary evidence, not a source" in r for r in t.assessment.reasons)


def test_cross_check_respects_the_budget():
    # No call is made beyond the budget; the required check could not run, so the draft is withheld.
    t, prov = run("In what year did the Berlin Wall fall?", prov=Scripted(("It fell in 1989.",)), budget_calls=1)
    assert kinds(prov) == ["draft"] and t.status == "failed" and t.answer == ""
    assert t.assessment.evidence == "insufficient_information"
    assert any("no call left" in r for r in t.assessment.reasons)
    assert t.knowledge_verification.outcome == "budget_exhausted" and not t.knowledge_verification.released


def test_cross_check_is_budgeted_up_front():
    est = estimate("Who wrote the novel Persuasion?")
    base = plan_request(est, "auto", lambda t: S.tiers[t], PROFILES["optimized"])
    rel = plan_request(est, "auto", lambda t: S.tiers[t], PROFILES["reliable"])
    assert rel.knowledge_check == "independent_answer" and base.knowledge_check is None
    assert rel.budget.max_model_calls == base.budget.max_model_calls + 1
    assert rel.budget.max_tokens_per_verify_call >= 256


def test_independent_answer_uses_a_different_model_from_the_drafter():
    t, prov = run("In what year did the Berlin Wall fall?", prov=Scripted(("It fell in 1989.",), (ind("1989"),)))
    (_, drafter), (_, checker) = prov.calls
    assert drafter != checker


def test_high_risk_verification_is_preserved_under_reliable():
    est = estimate("Is it safe to take 3000 mg of acetaminophen a day?")
    plan = plan_request(est, "auto", lambda t: S.tiers[t], PROFILES["reliable"])
    assert [s.kind for s in plan.steps][-1] == "verify" and plan.knowledge_check is None


def test_provider_fallback_keeps_the_knowledge_check():
    est = estimate("In what year did the Berlin Wall fall?")
    plan = plan_request(est, "auto", lambda t: S.tiers[t], PROFILES["reliable"])
    first = S.tiers[next(s.tier for s in plan.steps if s.kind == "model")].model

    class Gone(Scripted):
        def complete(self, model, messages, *, max_tokens, temperature):
            if model == first and messages[0].content != factcheck.INDEPENDENT_SYSTEM:
                self.calls.append(("draft", model))
                raise ProviderError(classify(status=404, body={"error": {"message": f"The model `{model}` does not exist",
                                                                         "code": "model_not_found"}}, model=model))
            return super().complete(model, messages, max_tokens=max_tokens, temperature=temperature)
    prov = Gone(("It fell in 1989.",), (ind("1989"),))
    t = execute(Gateway(prov, S), "In what year did the Berlin Wall fall?", plan, tools=TOOLS, estimate=est)
    assert kinds(prov) == ["draft", "draft", "independent"]
    assert t.status == "complete" and t.assessment.evidence == "model_cross_check"
    assert t.budget.model_calls_used <= t.budget.limits.max_model_calls


# ---------------------------------------------------------------- API + Live Ask page (reliable profile env)

def _api(q, env, prov, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("launch", Path(__file__).resolve().parent.parent / "scripts" / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    for k, v in launch.PROFILES[env].items():
        monkeypatch.setenv(k, v)
    g = Gateway(prov, S)
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: g)
    try:
        return TestClient(app).post("/ask", json={"query": q}).json()
    finally:
        app.dependency_overrides.clear()


def test_api_reliable_profile_answers_fe_without_a_model(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_view

    prov = Scripted(("Copper.",))
    t = _api("Which element has the symbol Fe?", "reliable", prov, monkeypatch)
    assert prov.calls == [] and t["status"] == "complete" and "Iron" in t["answer"]
    assert t["completion"]["source"] == "trusted_reference" and t["completion"]["source_urls"]
    why = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert why["Deterministic or model"].startswith("deterministic: a trusted local reference")
    assert "0 model calls" in why["Deterministic or model"]
    assert "elements.json#26" in why["Evidence obtained"]
    assert why["Knowledge dependency"].startswith("scientific technical")
    assert why["Evidence required"].startswith("yes, via a trusted local reference")
    assert "round trip" in why["Verification method"]
    assert why["Remaining uncertainty"].startswith("low")
    assert why["Final stopping reason"].startswith("`accepted`")
    assert "Deterministic answer (no model call)" in live_view.route_pathway(t)


def test_api_reliable_profile_shows_the_independent_check(monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
    import live_view

    prov = Scripted(("It fell in 1991.",), (ind("1989"),))
    t = _api("In what year did the Berlin Wall fall?", "reliable", prov, monkeypatch)
    assert t["status"] == "failed" and t["answer"] == ""
    why = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}
    assert "it did not see the draft" in why["Verification method"]
    assert "required check outcome: conflict (draft withheld)" in why["Verification method"]
    assert why["Deterministic or model"].startswith("model (1 answer call)")
    assert why["Remaining uncertainty"].startswith("unresolved")
    assert "Independent check" in live_view.route_pathway(t)
    calls = live_view.executed_calls(t)
    assert [c["call"] for c in calls] == ["first answer call", "independent check"]


def test_api_standard_profile_is_unchanged(monkeypatch):
    prov = Scripted(("Copper.",))
    t = _api("Which element has the symbol Fe?", "standard", prov, monkeypatch)
    assert t["status"] == "complete" and t["answer"] == "Copper." and "completion" not in t
    assert all(s["step"].get("tool") != "trusted_reference" for s in t["steps"])
    assert "knowledge_check" not in t["plan"] and "completion_policy" not in t["plan"]


def test_unknown_completion_policy_is_rejected_before_any_call(monkeypatch):
    monkeypatch.setenv("NR_COMPLETION_POLICY", "magic")
    prov = Scripted()
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: Gateway(prov, S))
    try:
        r = TestClient(app).post("/ask", json={"query": "What is 125 times 8?"})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 500 and "NR_COMPLETION_POLICY" in r.text and prov.calls == []
