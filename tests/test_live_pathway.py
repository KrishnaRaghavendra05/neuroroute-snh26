"""Live Ask with the pathway view: layout order, the data the renderer receives, stale results, API isolation
and inert rendering of model text. Fully offline: every request goes through a recording mock transport, and
the traces are real offline-pipeline traces (dashboard/scenarios.py, scripted FIXTURE replies)."""
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pathway_graph as pg  # noqa: E402
import scenarios  # noqa: E402
from strip_helpers import components, html_text, metric_notes, metric_strip  # noqa: E402
from test_live_ask import Recorder, ok, page, submit  # noqa: E402,F401
import live_client  # noqa: E402

EVIL = '<img src=x onerror="alert(1)"><script>alert(2)</script> ![p](https://example.invalid/t.png) [l](javascript:x) $x$'


@pytest.fixture
def http(monkeypatch):
    def install(*responses):
        rec = Recorder(*responses)
        monkeypatch.setattr(live_client, "TRANSPORT", httpx.MockTransport(rec))
        return rec
    monkeypatch.delenv("NEUROROUTE_API_URL", raising=False)
    return install


@pytest.fixture(scope="module")
def traces():
    return {k: scenarios.run(s) for k, s in scenarios.SCENARIOS.items()}


def views(at):
    return {c["data"]["view"]: c for c in components(at) if c["data"]}


def test_layout_order_outcome_metrics_pathway_evidence_details(http, traces):
    http(ok(traces["escalation"]))
    at = submit(page(), "What is 2359 * 47?")
    kinds = [type(e).__name__ for e in at.main.children.values()]
    order = [k for k in kinds if k in ("Alert", "Success", "Html", "UnknownElement", "Expander")]
    first_strip = next(i for i, h in enumerate(at.get("html")) if "nr-mstrip" in h.proto.body)
    assert at.success[0].value == "**Answer:** The answer is 110873."
    comps = components(at)
    assert [c["data"]["view"] for c in comps] == ["pathway", "evidence"]
    assert first_strip >= 0 and "Expander" in order
    # the technical tables sit in expanders after the components
    labels = [e.label for e in at.expander]
    assert labels.index("Evidence and verification") < labels.index("Confidence check (as recorded)")         < labels.index("Steps that actually ran")


def test_renderer_receives_the_graph_of_this_trace(http, traces):
    http(ok(traces["retry"]))
    at = submit(page(), "What is the capital of Australia?")
    g = views(at)["pathway"]["data"]["graph"]
    assert g["provenance"] == "new_live" and g["provenance_label"] == "Newly submitted live request"
    assert [n["type"] for n in g["nodes"] if n["seq"]][4:] == ["model_small", "confidence_check", "retry_same_model",
                                                                "confidence_check", "released_answer"]
    assert views(at)["evidence"]["data"]["graph"] == g
    m = metric_strip(at)
    assert (m["Same-model retries"], m["Tier escalations"], m["Reasoning tokens"]) == ("1", "0", "302")
    assert m["Request time (client, end to end)"].endswith(" ms")
    assert "plan's recorded policies match the optimized profile settings" in html_text(at)


def test_profile_is_never_claimed_without_recorded_policies(http, traces):
    t = dict(traces["direct"])
    t["plan"] = {k: v for k, v in t["plan"].items() if k not in ("truncation_retry", "medium_drafter", "token_policy")}
    http(ok(t))
    at = submit(page(), "Who painted the Mona Lisa?")
    text = html_text(at)
    assert "profile settings" not in text and "Reliable" not in text and "reliable" not in text


def test_zero_call_route_metrics(http, traces):
    http(ok(traces["reference"]))
    at = submit(page(), "Which element has the symbol Fe?")
    m, notes = metric_strip(at), metric_notes(at)
    assert m["Model calls (used / allowed)"].startswith("0 /") and m["Models used"] == "none"
    assert m["Estimated cost"] == "$0" and notes["Verification calls"] == "outcome: deterministic validation"
    g = views(at)["pathway"]["data"]["graph"]
    assert all(n["seq"] is None for n in g["nodes"] if n["group"] == "model")


def test_new_request_clears_the_old_pathway_and_reruns_send_nothing(http, traces):
    rec = http(ok(traces["escalation"]), httpx.Response(500, json={"detail": "boom"}))
    at = submit(page(), "What is 2359 * 47?")
    assert len(components(at)) == 2
    at.run()  # plain rerun: nothing sent, same result kept
    assert len(rec.requests) == 1 and len(components(at)) == 2
    at = submit(at, "A second question")
    assert len(rec.requests) == 2
    assert not components(at) and not metric_strip(at)  # the failed request shows no stale pathway
    assert "110873" not in html_text(at)


def test_blank_submission_clears_the_pathway(http, traces):
    rec = http(ok(traces["direct"]))
    at = submit(page(), "Who painted the Mona Lisa?")
    assert components(at)
    at = submit(at, "   ")
    assert len(rec.requests) == 1 and not components(at) and not metric_strip(at)


def test_component_sends_nothing_back(http, traces):
    """The pathway component is mounted without callbacks or state: graph interactions cannot rerun the page."""
    http(ok(traces["crosscheck"]))
    at = submit(page(), "Who painted the Mona Lisa?")
    for c in at.get("bidi_component"):
        p = c.proto
        assert p.component_name == "neuroroute_pathway"
        assert "setStateValue" not in p.js_content and "setTriggerValue" not in p.js_content
        assert "fetch(" not in p.js_content and "XMLHttpRequest" not in p.js_content and "innerHTML" not in p.js_content
        assert "http://" not in p.css_content and "https://" not in p.css_content and "@import" not in p.css_content


def test_model_text_is_inert_everywhere(http, traces):
    t = json.loads(json.dumps(traces["escalation"]))
    t["answer"] = "Answer " + EVIL
    for s in t["steps"]:
        if s.get("output"):
            s["output"] += " " + EVIL
        if s.get("assessment"):
            s["assessment"]["reasons"].append(EVIL)
    t["assessment"]["reasons"].append(EVIL)
    http(ok(t))
    at = submit(page(), "Question " + EVIL)
    # markdown: escaped, so no link, image, HTML or LaTeX can render
    assert at.success[0].value.startswith("**Answer:** Answer \\<img src=x onerror=\"alert(1)\"\\>")
    assert "\\!\\[p\\](https://example.invalid/t.png)" in at.success[0].value
    live = re.compile(r"(?<!\\)(?:!\\?\[|<img|<script|\[l\\?\]|\$x)")  # markup not preceded by an escape
    for m in at.markdown:
        assert not live.search(m.value), m.value
    for tbl in at.table:
        for v in list(tbl.value.astype(str).values.ravel()) + [str(i) for i in tbl.value.index]:
            assert not live.search(v), v
    # st.html bodies: escaped entities only
    for h in at.get("html"):
        assert "<script>" not in h.proto.body and "<img src=x" not in h.proto.body
    # the component receives the text as data (it inserts it with textContent)
    g = views(at)["pathway"]["data"]["graph"]
    assert EVIL in json.dumps(g, ensure_ascii=False).replace('\\"', '"')


@pytest.mark.parametrize("response,kind", [(httpx.Response(503, json={"detail": "no key"}), "missing_key"),
                                           (httpx.Response(200, json={"x": 1}), "bad_response"),
                                           (httpx.ConnectError("refused"), "unreachable")])
def test_api_errors_show_no_pathway(http, response, kind):
    http(response)
    at = submit(page(), "Who painted the Mona Lisa?")
    assert at.error and not components(at) and not metric_strip(at)


def test_partial_trace_renders_without_error(http):
    t = {"query": "q", "status": "failed", "stop_code": "step_failed", "answer": "", "draft": "",
         "steps": [{"step": {"kind": "model", "tier": "small"}, "status": "failed", "error": "provider timeout",
                    "model": "openai/gpt-oss-20b", "max_tokens": 128}]}
    http(ok(t))
    at = submit(page(), "Who painted the Mona Lisa?")
    g = views(at)["pathway"]["data"]["graph"]
    assert g["terminal"]["type"] == "execution_failure"
    assert metric_strip(at)["Estimated cost"] == pg.UNAVAILABLE  # no cost recorded: never shown as $0


DETAILED = ["Models used", "Input tokens", "Output tokens", "Reasoning tokens", "Same-model retries", "Tier escalations",
            "Verification calls"]


@pytest.mark.parametrize("key", ["escalation", "arithmetic", "retry"])
def test_three_primary_metrics_and_the_rest_in_collapsed_detailed_metrics(http, traces, key):
    from strip_helpers import detailed_metrics, primary_metrics
    http(ok(traces[key]))
    at = submit(page(), "What is 2359 * 47?")
    primary, detail = primary_metrics(at), detailed_metrics(at)
    assert list(primary) == ["Request time (client, end to end)", "Model calls (used / allowed)", "Estimated cost"]
    assert list(detail) == DETAILED  # every other recorded metric, in its original order, nothing dropped
    graph = pg.build(traces[key], provenance="new_live")
    want = {k: v for k, v, _ in graph["metrics"]}
    assert all(detail[k] == want[k] for k in DETAILED)
    assert primary["Model calls (used / allowed)"] == want["Model calls (used / allowed)"]
    assert primary["Estimated cost"] == want["Estimated cost"]
