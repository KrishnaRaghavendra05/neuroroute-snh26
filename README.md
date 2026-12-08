# NeuroRoute

Self-optimizing inference: each query gets its own compute path.

```
Input → Complexity Estimator → Model/Tool Graph → Execution → Confidence Check → Escalate / Stop
```

## Try the judge demo

Shows measured results from saved live runs. You don't need an API key, a server, model calls or any extra files. From the repo root, in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

These commands call the virtual environment's Python directly, so there is no activation step and no PowerShell execution-policy change. The Windows rehearsal used Python 3.14.6.

The browser tab that opens has four destinations in the navigation bar:

- **Home:** what NeuroRoute does, three verified highlights from the 31-question Reliability study, and the ways in.
- **Playground:** ask your own question (text, image or audio) against a running backend, or switch to **Offline demo · no backend** to replay twelve real routing scenarios with no backend or key.
- **Performance:** the recorded evidence, in three separate sections: **Adaptive vs Fixed** (18 development questions, adaptive NeuroRoute vs always-large), **Reliability study** (31 questions, Reliable vs Optimized profiles) and **Policy progression** (three adaptive policies). The saved-run browser is linked from there as the **Benchmark run viewer**.
- **How It Works:** the six stages of a request, with seven interactive example pathways.

**60-second guided demo.** On Home, click **▶ 60-second guided demo**. Five offline steps, each with its question, result, pathway and a one-sentence explanation:
1. A small-model answer.
2. A calculation with zero model calls.
3. A measured image.
4. An escalation.
5. A withheld answer.

Model replies in the demo are simulated, and are labelled as such. It needs no key, backend or network.

**90-second judge walkthrough**
1. **Home (10 s):** read the one-line pitch and the three figures. Each figure links to its evidence.
2. **Guided demo (40 s):** click **▶ 60-second guided demo**, then **Next →** through the five steps. Watch the pathway replay at each step, and click any node to inspect it.
3. **Performance (25 s):** **Adaptive vs Fixed** shows the trade-offs:
   - 15/18 correct vs 14/18;
   - 0 wrong releases vs 2;
   - 3.3% lower estimated cost;
   - 39.6% higher median latency.

   Then open **Reliability study** for the separate 31-question run.
4. **How It Works (15 s):** pick **Calculator**, then **Escalation**, and compare the two pathways.

The old page URLs (`/Policy_progression`, `/Reliability_study`, `/Explore_a_route`, `/Live_Ask`) still open, and highlight their new destination in the navigation.

**Asking your own question** in the Playground sends it to a running NeuroRoute API. Questions that need a model make real, billed Groq calls (see [Live Ask](#live-ask-your-own-question-real-backend)). Under the `reliable`, `scoped` and `scoped_checked` profiles, arithmetic, counting, element and unit facts, image and audio measurements and clarifications are answered locally with no model call. These **work without `GROQ_API_KEY`**, but the backend must still be running (see [Keyless operation](#keyless-operation-no-api-key)):

```powershell
.\.venv\Scripts\python.exe scripts/launch.py api --profile scoped_checked
```

The Playground shows a one-line status saying whether the backend is reachable. Home, Performance, How It Works, the guided demo and the offline demo never send anything.

Three tiers (Groq), each a different model:

| Tier | Default model | Input / output, USD per 1M tokens |
|---|---|---|
| small | `openai/gpt-oss-20b` | 0.17 / 0.36 |
| medium | `qwen/qwen3.8-27b` | 0.80 / 4.00 |
| large | `openai/gpt-oss-120b` | 0.33 / 0.71 |

Rates are Groq list prices from <https://console.groq.com/docs/models>, recorded 2026-12-02 in `MODEL_PRICES` in `neuroroute/config.py`. Every cost NeuroRoute reports is an **estimate** from them.

**Overrides:** set `NR_SMALL_MODEL`, `NR_MEDIUM_MODEL` or `NR_LARGE_MODEL` in `.env` or the environment.
- **Price follows the model:** a model's price is looked up by its ID, not its tier. Moving `openai/gpt-oss-120b` to the medium tier, for example, keeps the 120b rates.
- **Unknown cost:** a call's cost is unknown (`cost_usd: null`, never $0) for one of two reasons, recorded in the step's `cost_unknown_reason`:
  - **`missing_rates`: the model is unpriced.** A custom model that isn't in `MODEL_PRICES` still runs and keeps its answer and token usage, but has no rates to apply. Add its rates to `MODEL_PRICES` to estimate its cost.
  - **`missing_usage`: usage unavailable.** The provider did not supply all token counts needed to estimate this call's cost, on a model with nonzero rates. This covers:
    - a timeout or other provider error
    - a successful reply whose `usage` block is absent, `null`, or missing `prompt_tokens` or `completion_tokens`

    The provider may still have processed and billed tokens. The model's rates are still known.
  - **What is kept:** every reported count. A count that wasn't supplied shows as `0` and is listed in the step's `usage_missing` (`input_tokens` / `output_tokens`), so it is never mistaken for an explicit zero. A partial charge, such as input only, is never shown as the call's cost. A valid answer is still released through the normal confidence check.
  - **Budget:** it reconciles only to a supplied, positive output count. Missing output usage keeps the call's full reservation. Budget charges are token accounting, separate from these dollar estimates.
- **Known $0 cases:**
  - A call the budget blocks before it starts.
  - A model whose rates are both explicitly zero, even if its usage is missing.
  - A count that is missing only on a side whose rate is explicitly zero.
- **Incomplete totals:** any total that includes an unknown cost is `null`. That covers a trace's `total_cost_usd` and a benchmark record or arm's `cost_usd`. Alongside it:
  - `priced_cost_usd` is the **known-cost subtotal**.
  - `unpriced_models` lists models with missing rates.
  - `usage_unavailable_models` lists models with missing usage.
- **Dashboard:** it shows "incomplete (known-cost subtotal …; unpriced: … / usage unavailable: …)" and warns that the arms' costs are not comparable.
- **Earlier runs:** benchmark runs saved under `runs/` keep the models and rates they were made with.

## Setup

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then put GROQ_API_KEY in .env
```

## Run

```powershell
py scripts/smoke_tiers.py "What is 17 * 23?"   # Day 1: all 3 tiers, latency + cost
py -m pytest                                    # offline tests, no key needed
uvicorn neuroroute.api:app --reload             # API
streamlit run dashboard/app.py                  # dashboard
```

## Complexity estimator (Day 2)

`from neuroroute.estimator import estimate` and `estimate(query: str) -> Estimate`. It uses fixed rules, gives the same answer every time, runs offline, and reads only the query text. It answers three separate questions, and each rule that fires adds one line to `reasons` quoting the words that triggered it.

**1. How hard is it?** Count *work units*. Each signal counts at most 3.

| Signal | Example words | Work |
|---|---|---|
| Dependent step | then, after the discount, based on that | +1 each |
| Comparison | more than, cheaper, cheapest, compare | +1 each |
| Constraint | must, at least, within, under $50, but not | +1 each |
| Asks for reasoning | explain, why | +1 |
| Extra question | a second `?` | +1 each |
| 3+ quantities (years and room/page numbers ignored) | $80, 25%, $65 | +1 |
| Long request (over 60 words), only if other work was found | | +1 |

Levels: **0–1 work = easy** (one fact, one lookup, or one operation). **2–3 = medium** (a few dependent steps). **4+ = hard** (several interacting constraints or comparisons). `difficulty = 0.15 + 0.15 × work`, capped at 1.0.

**2. What capabilities does it need?** These are independent of difficulty.

| Hint | Fires when | Does not fire for |
|---|---|---|
| `needs_retrieval` | a determiner plus a document noun: "the campus handbook", "our docs" | "the book Dune", "what is a handbook?" |
| `needs_tools: ["calculator"]` | an arithmetic expression (18 × 7, 144/12, 17 - 8, "what is 17-8", 6 times 7, 25% off) or a money/quantity word (total, cost, discount, how many) next to a real quantity, or a request to count integers in a range by divisibility or a digit ("count the integers from 1 to 50 inclusive that contain the digit 0") | a year ("in 1990"), a room number, a date (04/05/2024, by 12/05), a clock time (7:45), "24/7", a range ("open 9-5"), "what times…" |

Dates, clock times and "24/7" are blanked out before any arithmetic matching, unless the request explicitly asks for math ("what is 24 / 7", "calculate 24/7"). A compact hyphen counts as subtraction only after a math cue ("what is", "calculate") or before "="; otherwise it is read as a range.

**3. Is it high-stakes?** `risk = 0.8` on dosage, legal, tax or safety terms. "Interact" counts only when a drug is named in the same request (a drug word or a generic-name stem like -profen, -farin, -olol), so "interaction design" stays at 0. Risk is independent of difficulty, so an easy question can still get a verification step.

**Boundary pairs**

| Example | Work | Level | What moved it up |
|---|---|---|---|
| What is 18 × 7? | 0 | easy | |
| What is 18 × 7, and is that more than 120? | 2 | medium | the result must also be compared (+1), and there are now 3 quantities (+1) |
| A jacket costs $80 and is 25% off. After the discount, is it within my $65 budget? | 3 | medium | |
| ...same, plus "shipping must stay under $10, and pick the cheaper of two stores" | 6 | hard | extra constraints and a comparison interact with the budget check |

All thresholds and trigger words are at the top of [estimator.py](neuroroute/estimator.py).

**Demo** (run from the repo root; no API key needed):

```powershell
@'
from neuroroute.estimator import estimate
for q in [
    "What is 18 * 7?",
    "According to the campus handbook, when does the library close on Friday?",
    "Pick a laptop under $900 that must weigh at most 1.5 kg, has at least 16 GB RAM but not an Intel chip, and is the cheapest of the three I listed.",
]:
    e = estimate(q)
    print(q)
    print(f"  level={e.level} difficulty={e.difficulty} retrieval={e.needs_retrieval} tools={e.needs_tools} risk={e.risk}")
    for r in e.reasons:
        print("  -", r)
'@ | py -
```

**What the Day 3 router gets:** `level` (easy/medium/hard), `difficulty` (0–1), `needs_retrieval` (bool), `needs_tools` (list, currently only `"calculator"`), `risk` (0 or 0.8), and `reasons` (a list of `category: text` lines for the trace and dashboard). `rationale` is the same reasons joined into one string.

## Router (Day 3)

`from neuroroute.router import route, UnsupportedToolError` and `route(est: Estimate) -> Plan`. It is a pure function: no network, provider, prices or tool execution, and it never changes the estimate.

| Estimate | Plan effect |
|---|---|
| level easy / medium / hard | one `model` step at tier small / medium / large |
| level missing | taken from `difficulty`: below 0.45 easy, below 0.75 medium, otherwise hard (the same boundaries as 0–1 / 2–3 / 4+ work units) |
| `needs_retrieval` | `retrieval` step |
| `"calculator"` in `needs_tools` | one `tool` step with `tool="calculator"` (duplicate hints are merged) |
| `risk >= 0.5` | model tier forced to large, plus a `verify` step after it. Other steps are kept |
| any other tool name | raises `UnsupportedToolError` (`.tools` lists them); no plan is returned |

**Step order** is always `retrieval → tool(calculator) → model → verify`. The executor runs the steps in order, and each step can use the outputs of every earlier step:

- the calculator can use passages found by retrieval;
- the model gets the query plus any retrieved passages and the calculator result;
- verify gets the query, the model's answer and that evidence.

Each plan has exactly one `model` step. The router leaves `args`, `budget_ms` and `budget_usd` empty: operands, passages and budgets come from later steps or callers, never from guesses. The verify step's tier is left unset for Day 4 to choose.

### Experimental: price-based medium drafter (opt-in)

`NR_MEDIUM_DRAFTER=price_dominant` (default `medium`) is read per request by `POST /ask` and by the benchmark's adaptive arm. Both apply the same rule, `neuroroute.drafter.apply_medium_drafter`, after `route()`, because only then are the gateway's resolved tier prices known. The router itself stays price-free.

- **Eligible plans:** answer length `auto`, exactly one model step on the medium tier, and no verify step. High-risk routes and biography reference checks keep their plan.
- **Which tier drafts:** a stronger configured tier takes the draft only when:
  - both of its rates are known;
  - neither rate exceeds the medium model's rate;
  - its worst-case output cost for the request is lower. That cost is `price_out` × the plan's `max_output_tokens`.

  Ties, an unpriced medium model and unpriced stronger models all keep medium. With the default models, an eligible route therefore drafts on `openai/gpt-oss-120b` instead of `qwen/qwen3.8-27b`.
- **What stays the same:** only the model step's tier changes. Retrieval, tools, caps, the truncation-retry cap and policy, and the call ceiling all stay as routed. Later calls still skip any model that already drafted.
- **Trace:**
  - `plan.medium_drafter` records the policy.
  - An eligible plan's model step carries `args.nominal_tier = "medium"` and `args.drafter_reason`, which gives both prices.
  - In the benchmark, `summary.json` has `generation.adaptive_medium_drafter`, and each `results.jsonl` row has `drafter_reason`.
- **Consequence:** the draft now runs on the largest tier, so a completed draft that the confidence check rejects (for example, a calculator mismatch) has no stronger tier to escalate to. It is withheld instead. A cut-off draft still gets its same-model retry under `NR_TRUNCATION_RETRY=same_model_larger_cap`.
- **The always-large baseline** keeps its fixed one-call, 512-token plan.

### Experimental: adaptive first-call allocation (opt-in)

`NR_TOKEN_POLICY=adaptive_first_call` (default `route_cap`) is read per request by `POST /ask`, the offline Explore page and the benchmark's adaptive arm. All three build plans through `neuroroute.planning.plan_request`, and `router.first_call_allocation` owns the rule. It sizes only the **first** answer call of an Auto route without a verify step, from typed estimator signals (`Estimate.signals`):

| Workload | When | First-call cap |
|---|---|---|
| direct | none of the triggers below | the route cap (easy 128, medium 256) |
| multi_step | a word problem combining 3+ quantities (not a bare expression), a range count, a dependent step, retrieval plus a computed amount, or 2+ comparisons/constraints | 512 |
| complex | a hard route on the top tier with no verify step, so no later answer call can run | the route's whole allowance (at most 1024) |

- **Budget:** the call ceiling and the regeneration cap are unchanged. The request total grows only to fit the first cap plus one regeneration at the route cap. Under `NR_TRUNCATION_RETRY=same_model_larger_cap` the easy, medium and hard totals stay 640, 768 and 1024. A same-model retry is kept only while it is larger than the first cap.
- **Cut-off answers:** under this policy, a cut-off answer is never followed by a call whose cap is not larger. The request stops `budget_exhausted` with the reason.
- **Unchanged:** Brief, Detailed, long-form Auto, high-risk and biography routes.
- **Trace:** `plan.token_policy` and `plan.first_call` record the workload, the triggers, the caps and an explanation. The benchmark records `generation.adaptive_token_policy` and per-row `first_call_workload` / `first_call_explanation`.

### Experimental: answer-scope token allowances (opt-in)

Two short questions can need very different answers. "What year did WW2 end?" wants one number; "Who all were involved in WW2?" wants a list. Both are *easy* to the difficulty estimator (no steps, comparisons or constraints), so both used to get the same 128-token Auto cap, and the list was cut off. The estimator now records a separate **answer scope** on every estimate (`estimate.answer_scope`, `neuroroute/answer_scope.py`). It uses local word rules, with no model and well under a millisecond.

| Scope | Cues (examples) | Auto cap per answer call |
|---|---|---|
| `simple_fact` | none of the cues below ("What year did WW2 end?") | 256 |
| `short_explanation` | why, how does …, explain, describe, "the difference between X and Y" | 512 |
| `enumeration` | who all, list, "name three", which countries, "what are the main causes", involved in | 1,024 |
| `overview` | history of, an overview of, summarise, timeline of, tell me about | 1,024 |
| `multi_part` | two or more separate requests | 256 per part (512–1,024) |
| `comparison` | compare, contrast, differences, similarities, pros and cons, X vs Y | 1,536 |
| `detailed_explanation` | in detail, in depth, thoroughly, comprehensive, everything about | 2,048 |
| `complex_reasoning` | a hard route | 2,048 |

- **How the cap is chosen:** when several cues match, the largest cap wins and every cue is recorded. An explicit request for brevity ("in one sentence", "briefly", "short answer") lowers the cap one step and never raises it. Request words used as nouns ("the list price", "name the capital of Peru", "summary judgment") stay simple facts.
- **These are starting limits to benchmark, not measured optima.** Complex reasoning stays at 2,048, the Detailed cap, until a benchmark justifies 4,096. Simple facts start at 256, not 128, because live runs found reasoning models spending a 128-token cap before writing any visible text.
- **Who reads it:** only `NR_TOKEN_POLICY=answer_scope`. That is `adaptive_first_call` plus scope-sized Auto caps, and it applies to every answer call, regenerations included. The cap is never below the route's own cap. Every other policy ignores the scope (tested byte for byte). Brief and Detailed keep their caps. The call ceiling, tier, tools, risk handling and verifier cap are unchanged. The request total is calls × cap, as with Detailed.
- **Cut-off answers:** as under `adaptive_first_call`, a cut-off answer is never followed by a call with an equal or smaller cap. A simple fact still gets its 512-token same-model retry under `NR_TRUNCATION_RETRY=same_model_larger_cap`.
- **Trace and dashboard:** `plan.answer_scope` records the scope, the cap and the cues. Live Ask shows it in the token budget and under **Why this route?**, and the pathway shows it on the Estimator and Router nodes.
- **Profile:** `py scripts/launch.py all --profile scoped` runs reliable with `NR_TOKEN_POLICY=answer_scope`. It is experimental and not a production default.
- **Measured so far:** only in small live development checks (see [Live development checks](#live-development-checks-not-the-published-benchmark)), not in the published benchmark. Bigger caps are ceilings, and you pay only for generated tokens, but a longer answer takes longer to generate.

### Experimental: Scoped Checked (scope-aware retries and list verification)

`NR_FACT_POLICY=knowledge_checks_scoped` (profile `scoped_checked`) is `scoped` plus four changes. They were built from failures seen live, and every other profile is unchanged.

- **List-aware independent check.** For an enumeration question, the cross-check model is asked for a comma-separated list, and the draft is compared item by item, with a small alias table (US / United States, UK / Britain, ...).
  - **agree** only when every item is asserted, none is negated, and nothing else is claimed.
  - **unverified detail** when content is left once the items are removed: an extra item (in any case), a description, a qualifier such as "and others", or a wrong count. This is never certified: one shorter re-draft is tried within the budget, otherwise nothing is released.
  - **inconclusive** when an item is missing; **conflict** when an item is negated.
  - Framing words ("consists of", "the complete list", "the main ones") and the cross-check's own group labels are not claims.
- **The check waits for a complete draft.** A first draft that was cut off is never released, so the check is not spent on it.
- **One larger same-model retry.** After a cut-off draft, one retry at twice the answer cap (at most 2,048), budgeted up front. The call ceiling is unchanged.
- **Scope guidance in the prompt.** Lists, overviews and comparisons are asked to start with the answer and skip preambles. Lists are also asked to group items, put the major ones first, and say whether the list is complete or representative, never presenting a partial list as complete.
- **A 512-token allowance for the list check.** It replaces 256 for enumeration questions only. Live, a broad list check spent 254 of 256 tokens on reasoning and was cut off. The request total grows by exactly that difference, and a cut-off check is still never accepted. The trace records `plan.verify_cap_reason`, and the Live Ask budget inspector shows the allowance and its reason.

**Limitation:** open-ended "who all" questions such as "who all were involved in world war 2" are still withheld. A good answer names more participants than the cross-check's list, and the strict list check cannot certify those extras. This is the intended safe outcome, not a wrong release.

## Executor (Day 3)

```python
from neuroroute.executor import execute, InvalidPlanError
execute(gw: Gateway, query: str, plan: Plan, *,
        retriever: Retriever | None = None,                  # (query) -> Passage(source, text)
        tools: Mapping[str, ToolHandler] | None = None,      # (query, passages) -> ToolResult
        estimate: Estimate | None = None,                    # recorded on the trace
        ) -> Trace
```

The executor runs the plan's steps in order and passes each successful result forward. The model gets the original question plus labeled `[Source: id]` and `[Tool result: name]` blocks. The planned model step runs once, at the tier the plan chose. Further model steps are added only by automatic escalation (Day 5, below). It checks the plan before running anything and raises `InvalidPlanError` on a malformed one. It never changes the caller's plan, and no evidence carries over from one request to the next.

| `Trace.status` | Meaning |
|---|---|
| `complete` | every step finished `ok` or `not_applicable`; `answer` holds the answer |
| `failed` | one step `failed` (missing handler, handler error, `ModelResult.error`, or a blank model reply, whose tokens and cost are still recorded); later steps are `skipped`; `answer` is empty |
| `needs_escalation` | terminal: the latest draft was rejected by the confidence check and no higher tier with an unused model ID exists (`stop_code: "no_stronger_model"`); the draft stays in `draft`, `answer` is empty, and `stop_reason` says why |
| `budget_exhausted` | a needed call (primary, verifier or regeneration) was blocked by the request budget; `stop_reason` names the limit |
| `awaiting_verification` | high-risk draft, but no tier with a different model ID is configured to verify it; the verify step is `pending`, the output is in `draft`, and `answer` is empty |

Each step records `status`, `started_at` (wall clock), `latency_ms` (monotonic), `output` or `error`, and `cost_usd`. Retrieval steps also record `source`. Model steps also record `model`, `input_tokens` and `output_tokens`. Costs are **estimates** from the per-token rates in `config.py`. A step's `cost_usd` is `null` when its cost is unknown (never $0). Its `cost_unknown_reason` is `missing_rates` for an unpriced model, or `missing_usage` for an attempted call whose usage is incomplete. `usage_missing` lists any token count the provider did not supply. `total_latency_ms`, `total_cost_usd`, `priced_cost_usd`, `unpriced_models` and `usage_unavailable_models` are included when the trace is serialized. `total_cost_usd` is `null` if any step's cost is unknown, and `priced_cost_usd` is then the subtotal of known charges. `confidence` and `assessment` are filled in by the Day 4 confidence check (see below).

Offline demo (a fake provider and fixture handlers; all numbers are demo data):

```powershell
@'
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.estimator import estimate
from neuroroute.router import route
from neuroroute.executor import execute
from neuroroute.schemas import Passage, ToolResult

class DemoProvider:  # offline stand-in for Groq; fixed token counts
    def complete(self, model, messages, *, max_tokens, temperature):
        return ProviderReply(f"[demo answer from {model}]", 150, 40)

def demo_retriever(query):  # FIXTURE, not real retrieval
    return Passage(source="campus-handbook#housing-fees", text="Dorm fee: $1,200 per semester.")

def demo_calculator(query, passages):  # FIXTURE, not the real calculator
    return ToolResult(status="ok", output="3 x 1200 = 3600")

gw = Gateway(DemoProvider(), Settings(groq_api_key="demo"))
for q in ["According to the campus handbook, what is the total dorm fee for three semesters?",
          "Is it safe to take ibuprofen with warfarin?"]:
    t = execute(gw, q, route(estimate(q)), retriever=demo_retriever, tools={"calculator": demo_calculator})
    print(q)
    for s in t.steps:
        what = s.step.tier or s.step.tool or ""
        extra = f"source={s.source}" if s.source else f"model={s.model} tokens={s.input_tokens}+{s.output_tokens} est_cost=${s.cost_usd:.6f}" if s.model else ""
        print(f"  {s.step.kind:9} {what:10} {s.status:15} {s.latency_ms:6.2f} ms  {extra}  {s.output[:40]!r}")
    print(f"  => status={t.status} answer={t.answer!r} draft={t.draft!r}")
    print(f"     demo totals: {t.total_latency_ms:.2f} ms, est ${t.total_cost_usd:.6f}\n")
'@ | py -
```

## Local retrieval (Day 3)

```python
from neuroroute.tools.retrieval import LocalRetriever, RetrievalError
retriever = LocalRetriever()                    # loads data/corpus/*.md once; or LocalRetriever(path)
trace = execute(gw, query, plan, retriever=retriever.retrieve)
```

`data/corpus/` is a **fictional demo campus handbook** (refunds, housing, library). It is not a real institution's policy. Each `##` heading is one passage, with a source ID like `refunds.md#refund-policy`. `retrieve(query)` returns the best section's original text as a `Passage`.

**Ranking:** the query and each section are lowercased and split into words. Stopwords and topic-free words ("campus", "handbook", "policy", "summarize") are dropped, and common endings are trimmed (`closes` → `clos`). A section scores the sum of the IDF weights of the query terms it contains, so a rare word like "refund" counts for more than a common one. A section must contain at least **half** of the query's terms. It must also contain at least one of the query's **subject** words, meaning any term that isn't an attribute such as hours, deadline, fee, cost, open/close or a weekday. So "museum hours" and "museum on Friday" need a passage that mentions museums, and a passage that only shares "hours" or "Friday" doesn't count. Attribute words still raise the score of a section that does match the subject. A query made only of attribute words ("what are the hours?") matches nothing. The highest score wins, and ties go to the alphabetically first source ID. If nothing qualifies, `RetrievalError` is raised; the executor records it as a failed retrieval step and skips the model. A missing or empty corpus raises `CorpusError` naming the directory.

Offline demo (the retrieval is real; the model reply is a fixture):

```powershell
@'
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.estimator import estimate
from neuroroute.router import route
from neuroroute.executor import execute
from neuroroute.tools.retrieval import LocalRetriever

class FixtureProvider:  # OFFLINE FIXTURE, not a real model
    calls = 0
    def complete(self, model, messages, *, max_tokens, temperature):
        FixtureProvider.calls += 1
        return ProviderReply("[fixture model reply]", 200, 50)

retriever = LocalRetriever()  # real retrieval over data/corpus/*.md
for q in ["Summarize the refund policy in our docs.",
          "According to the campus handbook, what is the parking permit renewal deadline?"]:
    FixtureProvider.calls = 0
    plan = route(estimate(q))
    t = execute(Gateway(FixtureProvider(), Settings(groq_api_key="demo")), q, plan, retriever=retriever.retrieve)
    print("Q:", q)
    print("  route:", " -> ".join(s.kind + (f"({s.tier})" if s.tier else "") for s in plan.steps))
    print("  steps:", ", ".join(f"{s.step.kind}={s.status}" for s in t.steps))
    r = t.steps[0]
    if r.source:
        print("  source:", r.source)
        print("  passage:", r.output.replace("\n", " ")[:400])
    else:
        print("  retrieval error:", r.error)
    print("  provider calls:", FixtureProvider.calls, "| trace status:", t.status, "| answer:", repr(t.answer), "\n")
'@ | py -
```

## Calculator (Day 3)

```python
from neuroroute.tools.calculator import calculate       # (query, passages) -> ToolResult
trace = execute(gw, query, plan, retriever=retriever.retrieve, tools={"calculator": calculate})
```

It is deterministic and offline, and never uses `eval`, `exec` or a shell. It returns `ok`, `not_applicable` (nothing to compute, so the model still runs) or `error` (a calculation was asked for but can't be done, so the model is skipped).

- **Direct arithmetic:** handles one explicit expression with `+ - * / × ÷`, parentheses, decimals, unary minus and thousands commas. It uses a small recursive-descent parser with normal precedence and `Decimal` arithmetic, so `0.10 + 0.20 = 0.30`. Results that need more than 10 decimal places are rounded and shown with `≈` (`24 ÷ 7 ≈ 3.4285714286`). Dates, clock times, "24/7" and ranges like "9-5" are not arithmetic unless the user explicitly asks ("calculate 24/7").
- **Rate × count from evidence:** for a question like "total … for three semesters" (digits or one–twelve; semester, term, month, year, week, day or night), it reads every "$X per semester" in the retrieved passages. Each rate is labelled with the words of its own sentence, minus the passage title. A rate is chosen only by words the question shares with that label and not with the others ("double" vs "single"), never by its position. The output is the equation plus the rate sentence and source ID, for example `$1,450 × 3 = $4,350 (… [source: housing.md#dorm-fees])`. If the type isn't specified, there's no rate, or the evidence conflicts, it returns `error` and explains why.
- **Counting integers in a range:** "How many integers from 20 to 59 inclusive are divisible by 3 or 5 but not by 7?" or "… contain the digit 4 at least once?". It uses only the question. Supported conditions: divisible by A, or by A or B (a number divisible by both counts once), optionally "but not by C" / "excluding multiples of C"; or containing digit D (0–9) at least once (each integer counts once). The range must be "from A to B", "from A through B", "A through B" or "between A and B", must say "inclusive", and must use whole numbers from 0 to 10¹⁵ with at most 1,000,000 integers (checked before counting). "Positive integers" narrows the interval to 1 and up, and the output says which interval was checked. Decimal digits written in another script (full-width "１") are read as 0–9 and the output notes it. The whole request must parse: an extra condition ("… and are even"), punctuation other than a sentence-ending "?" or "." ("divisible by 3!"), a missing "inclusive", a zero divisor or an oversized range returns `error` naming the problem, so the model is skipped and no partial count is released. The output is `count = 16 (integers from 20 to 59 inclusive, 40 checked; counted if …)`.
- **Type check:** even when the evidence has only one rate, the calculator compares the question's words with that rate's sentence. If each mentions something the other doesn't (a "standard double" question against a "Single rooms" sentence), it returns `error` instead of reusing the wrong rate.
- **Limits:** no powers, percentages, functions, units or worded operators ("six times seven"). After a math cue ("calculate", "compute", "what is", …), the whole clause up to `?`, `;`, `, ` or a sentence-ending `.` must parse. Any unsupported part (`1e3`, `3x`, `6!`, `^`, `%`) fails the whole request with `error`; it never computes a fragment such as "3 + 4". Without a cue, an expression glued to unreadable characters is also an error; one expression per request; rate × count only (no discounts or combined fees); a rate must be written as "$X per <unit>", one per sentence.

```powershell
@'
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.estimator import estimate
from neuroroute.router import route
from neuroroute.executor import execute
from neuroroute.tools.retrieval import LocalRetriever
from neuroroute.tools.calculator import calculate

import re

class FixtureProvider:  # OFFLINE FIXTURE reply, not a real model
    calls = 0
    def complete(self, model, messages, *, max_tokens, temperature):
        FixtureProvider.calls += 1  # echoes the calculator result, so the draft is accepted (no Day 5 retry)
        m = re.search(r"\[Tool result: calculator\]\n.*?= (\$?[\d,.]+)", messages[-1].content)
        return ProviderReply(f"The answer is {m.group(1)}." if m else "[offline fixture reply]", 150, 30)

retriever = LocalRetriever()  # real retrieval over data/corpus
for q in ["What is 1847 * 392?",
          "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?",
          "According to the campus handbook, what is the total dorm fee for three semesters?"]:
    FixtureProvider.calls = 0
    plan = route(estimate(q))
    t = execute(Gateway(FixtureProvider(), Settings(groq_api_key="demo")), q, plan,
                retriever=retriever.retrieve, tools={"calculator": calculate})
    print("Q:", q)
    print("  route:", " -> ".join(s.kind + (f"({s.tier or s.tool})" if (s.tier or s.tool) else "") for s in plan.steps))
    print("  steps:", ", ".join(f"{s.step.kind}={s.status}" for s in t.steps))
    for s in t.steps:
        if s.source:
            print("  retrieval source:", s.source)
        if s.step.kind == "tool":
            print("  calculator:", s.output if s.status == "ok" else s.error)
    print("  model calls:", FixtureProvider.calls, "| trace status:", t.status, "\n")
'@ | py -
```

## Adaptive API (Day 3)

`POST /ask` with `{"query": "<non-blank string>"}`, plus an optional `"answer_length": "brief" | "auto" | "detailed"` (default `"auto"`; see [Answer length](#answer-length)). NeuroRoute estimates the question, routes it, and executes the plan with the real retriever and calculator. It returns the full `Trace`: the estimate and reasons, the plan, each step's outcome, sources, tool output, model ID and tokens, and `total_latency_ms` and `total_cost_usd` (an **estimate** from the configured rates).

| Situation | HTTP | Body |
|---|---|---|
| final answer produced | 200 | `status: "complete"`, `answer` set |
| draft rejected by the confidence check and corrected by a stronger model | 200 | `status: "complete"`, `answer` = the accepted replacement, `escalations` ≥ 1 |
| draft rejected and no stronger distinct model left (calculator mismatch, invented citation, negative verdict) | 200 | `status: "needs_escalation"`, `stop_code: "no_stronger_model"`, `draft` set, `answer` empty |
| high risk, no distinct verifier model configured | 200 | `status: "awaiting_verification"`, `draft` set, `answer` empty |
| a step failed (retrieval, calculator, provider) | 200 | `status: "failed"`; the failed and skipped steps and earlier evidence are kept |
| missing, blank or non-string `query`, an `answer_length` other than the three lowercase values, or any extra field such as `tier` | 422 | no model call |
| no `GROQ_API_KEY` configured, and the request needs a model call | 503 | short message naming the key, never the key itself |
| no `GROQ_API_KEY` configured, and the request completes deterministically (reliable, scoped, scoped_checked; see [Keyless operation](#keyless-operation-no-api-key)) | 200 | the local answer, 0 model calls, $0 |

| a needed model call blocked by the request budget | 200 | `status: "budget_exhausted"`, `stop_reason` names the limit; no extra provider call |

### Biography lookups: source-backed verification

A short question about a named person ("Who is Ali Hazelwood?", "Where does Kazuo Ishiguro live now?", "What is X's nationality?") is looked up in a small local reference collection, `data/references/people.json`. It is separate from the fictional campus handbook and from the evaluation set. Each entry has a subject id, a name, short paraphrased facts and the authoritative pages they come from. Today it holds Ali Hazelwood (her official site and Penguin Random House) and Kazuo Ishiguro (NobelPrize.org).

| Lookup result | What happens | Calls (easy route) |
|---|---|---|
| **matched** (exactly one full name or alias) | The passage goes to the draft model and to a **different** verifier model. The verifier may use only the passage, and every material claim (origin, residence, education, jobs, works, dates) needs its own support. `supported` → released. `contradicted` (explicit conflict) or `insufficient_evidence` (a claim the source doesn't settle, even if the rest is accurate) → **withheld**, not regenerated, with the reason in `stop_reason`. | 2: draft + verification, the same budget as any easy route |
| **ambiguous** (several matches, or only part of a name such as a surname) | No passage is attached. The lookup step shows the candidates, and verification is skipped. | 1 |
| **none** | No passage is attached. The lookup step says so, and verification is skipped. The answer is released as before, marked "not source-verified: … from the model's own knowledge". | 1 |

The lookup step records `source` (e.g. `people.json#ali-hazelwood`) and `source_urls`, and Live Ask shows both in its steps table. The global threshold (0.5) and all budgets are unchanged. On an easy Auto route the verifier's reply is capped at 128 tokens; a verdict cut off at that cap fails the step, and nothing is released.

To force a particular model, use `POST /tier` with `{"query": ..., "tier": "small"|"medium"|"large"}`. `/ask` never accepts a tier.

**Offline** (the HTTP app with a fixture gateway; no key needed):

```powershell
@'
from fastapi.testclient import TestClient
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

class FixtureProvider:  # OFFLINE FIXTURE, not a real model
    calls = 0
    def complete(self, model, messages, *, max_tokens, temperature):
        FixtureProvider.calls += 1  # a correct, cited fixture draft, so no regeneration (Day 5)
        return ProviderReply("The total is $4,350 [housing.md#dorm-fees].", 150, 30)

gw = Gateway(FixtureProvider(), Settings(groq_api_key="offline-fixture"))
app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
r = TestClient(app).post("/ask", json={"query": "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"})
t = r.json()
print("HTTP", r.status_code, "| trace status:", t["status"], "| level:", t["estimate"]["level"])
print("steps:", " -> ".join(f"{s['step']['kind']}={s['status']}" for s in t["steps"]))
for s in t["steps"]:
    if s["source"]: print("source:", s["source"])
    if s["step"]["kind"] == "tool": print("calculator:", s["output"].split(" (")[0])
    if s["step"]["kind"] == "model": print("model tier:", s["step"]["tier"], "| model:", s["model"], "| tokens:", s["input_tokens"], "+", s["output_tokens"])
print("provider calls:", FixtureProvider.calls, "| est. cost (fixture):", f"${t['total_cost_usd']:.6f}", "| latency (offline):", f"{t['total_latency_ms']:.1f} ms")
'@ | py -
```

**Live** (needs `GROQ_API_KEY` in `.env`):

```powershell
uvicorn neuroroute.api:app --port 8000
```

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body '{"query": "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?"}' | ConvertTo-Json -Depth 8
```

## Image question: red vs blue (vision tool)

`POST /ask` accepts one optional field, `image`: a base64 PNG, either plain or as `data:image/png;base64,…`. Text-only requests are unchanged.

**Limits:**
- at most **1,000,000** decoded bytes
- at most **1,000,000 pixels**, and **4,096** per side

A malformed, oversized or non-PNG attachment gets **HTTP 422** (`{"detail": "image: …"}`) before any provider call. A structurally invalid body also gets a 422 before any provider call, for example a missing `query` or an `image` sent as a list or object. That 422 lists each field's location, type and message (`{"detail": [{"loc": ["body", "query"], "type": "missing", "msg": "Field required"}]}`). No `/ask` 422 ever echoes the submitted values, so image data never comes back. `/tier` keeps FastAPI's default 422.

**Routing:**
- **What counts as a red-versus-blue question:** it must name both colours **and** tie them to image coverage, area or pixel quantity ("cover", "area", "pixels", "majority of this image", "dominates the image"). A bare "more" isn't enough, so "Is red wine more expensive than blue cheese?" stays a text question even with an image attached.
- **Red-versus-blue question plus an image** ("Does red or blue cover more of this image?", "Are there more red or blue pixels?"): the estimator adds the tool `vision_red_blue` with the reason "vision: asks whether red or blue covers more of the attached image". The tool counts the actual pixels, and its evidence is recorded on the trace's tool step and sent to the model as a `[Tool result: vision_red_blue]` block.
- **Any other question with an image** ("Who painted the Mona Lisa?"): the ordinary text route runs, and no pixels are measured.
- **A question that refers to an image ("this image", "the attached image") but attaches none:** HTTP 200 with `status: "needs_clarification"`, `stop_code: "needs_clarification"`, and a `stop_reason` such as "needs clarification: the question refers to 'this image', but no image was attached". Zero provider calls are made. A red-versus-blue question that names no image ("Are there more red or blue pixels?") is treated as a text question.

**Counting rule** (in `neuroroute/tools/vision.py`; pixels are converted to 8-bit RGBA):
- **Red:** R > G and R > B.
- **Blue:** B > R and B > G.
- **Fully transparent** pixels (alpha 0) are ignored.
- **Partially transparent** pixels count as whole pixels, judged by their RGB values.
- **Everything else** counts toward neither colour.
- **Result:** `red`, `blue`, `tie` (equal and non-zero) or `none`.

**Confidence check:** the draft's concluded colour must match the measured result. A wrong or unclear colour escalates, just like a calculator mismatch.
- **Which sentence:** the check reads the draft's last sentence that names a colour, a tie or "no red or blue".
- **Clauses:** it reads each comparison inside its own clause, so "Between red and blue, blue covers more" means blue.
- **Direction:** "Red covers less" or "red has fewer pixels" means blue.
- **Negation:** a negated tie ("It is not a tie") or a negated comparison, with no stated winner, is **unclear**.
- **Repeated mistakes:** if every attempt repeats a wrong or unclear answer, nothing is released; a later correct draft can pass.

**Privacy:** the image bytes stay local to the request, in a per-request tool handler. They never appear in prompts, traces or logs.

Offline example (the model replies come from the scripted fixture; the pixel counts are real):

```powershell
@'
import base64, io
from PIL import Image
from fastapi.testclient import TestClient
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.fixtures import OfflineFixtureProvider
from neuroroute.models.gateway import Gateway

def png(red, blue):  # a 1-row PNG: `red` red pixels then `blue` blue pixels
    img = Image.new("RGBA", (red + blue, 1))
    img.putdata([(255, 0, 0, 255)] * red + [(0, 0, 255, 255)] * blue)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

settings = Settings(groq_api_key="offline-fixture")
client = TestClient(app)
for query, image in [("Does red or blue cover more of this image?", png(6, 3)),
                     ("Does red or blue cover more of this image?", png(3, 6)),
                     ("Who painted the Mona Lisa?", png(6, 3))]:
    gw = Gateway(OfflineFixtureProvider(settings), settings)
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(gw)
    t = client.post("/ask", json={"query": query, "image": image}).json()
    route = " -> ".join(s["step"]["tool"] or s["step"]["tier"] for s in t["steps"])
    tool = next((s["output"] for s in t["steps"] if s["step"]["kind"] == "tool"), "no pixel measurement")
    print(f"{query}\n  route: {route}\n  measured: {tool}\n  {t['status']}: {t['answer']}\n")
'@ | py -
```

## Audio question: which half is louder (audio tool)

`POST /ask` also accepts one optional field, `audio`: a base64 WAV, either plain or as `data:audio/wav;base64,…`. Text-only and PNG requests are unchanged.

**Supported format:** uncompressed RIFF/WAVE PCM, **mono**, **signed 16-bit little-endian**, with at least 2 frames.

**Limits:** at most **2,000,000** decoded bytes and **960,000 frames**.

A malformed, truncated (declared frames missing), oversized or unsupported attachment gets **HTTP 422** (`{"detail": "audio: …"}`) before any provider call. A structural error, such as `audio` sent as a list, names the field. No `/ask` 422 echoes the payload.

**Routing:**
- **Halves loudness question plus audio** ("Which half of this recording is louder?", or "…louder, the first or the second?"): the estimator adds `audio_half_levels` with the reason "audio: asks whether the first or second half of the attached recording is louder". The question needs a loudness cue (louder, quieter, volume, RMS…) plus either "which half" / "which of the two halves", or halves naming both "first" and "second".
- **Any other question with a WAV attached** ("Who painted the Mona Lisa?", "Which half of the recording features the interview?"): the text route runs, and no samples are measured. With both a PNG and a WAV attached, only the measurement that matches the question runs.
- **Halves question that names a recording but attaches no audio:** HTTP 200 with `status: "needs_clarification"`, `stop_code: "needs_clarification"`, and a `stop_reason` such as "needs clarification: the question refers to 'this recording', but no audio was attached". Zero provider calls are made.

**Rule** (`neuroroute/tools/audio.py`; "louder" means higher **RMS amplitude**):
- The recording is split into two windows of `n // 2` frames; with an odd frame count, the middle frame is omitted.
- The exact integer sums of squared samples are compared **before** any rounding. Averaging the waveform is never used, because alternating ± samples average to zero yet are loud.
- The evidence reports the frames per half, each half's RMS in 16-bit sample units, and `result: first | second | equal | silent`. `silent` means both windows are all zero.

**Answer convention:** the evidence asks the model for one line, `Louder half: first|second|equal|silent`, and no other text. The confidence check validates the **whole** draft before comparing it with the measured result.
- **Accepted:** exactly one verdict line, in any case and spacing, optionally followed by a parenthesised RMS annotation and a final `.` or `!`. For example: `Louder half: second (first-half RMS 100.00, second-half RMS 3000.00).`
- **Unclear:** a verdict inside a quotation or other prose, a list of alternatives ("second or first"), a retraction, a second verdict, or a non-RMS note.
- A contradicting answer, or a missing, unclear or invalid line, escalates under the usual budget.
- A later correct draft can be released.
- If every draft is wrong, nothing is released.

**Privacy:** the audio bytes stay in a per-request handler and never appear in prompts or traces.

Offline example (the RMS values are real measurements; the model replies and token costs come from the scripted fixture):

```powershell
@'
import base64, io, struct, wave
from fastapi.testclient import TestClient
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.fixtures import OfflineFixtureProvider
from neuroroute.models.gateway import Gateway

def wav(samples):  # mono, 16-bit PCM, 8 kHz
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return base64.b64encode(buf.getvalue()).decode()

quiet, loud = [100, -100] * 400, [3000, -3000] * 400   # alternating: the waveform averages to 0
settings = Settings(groq_api_key="offline-fixture")
client = TestClient(app)
Q = "Which half of this recording is louder?"
for query, audio in [(Q, wav(quiet + loud)), (Q, wav(loud + quiet)), ("Who painted the Mona Lisa?", wav(quiet + loud))]:
    provider = OfflineFixtureProvider(settings)
    gw = Gateway(provider, settings)
    app.dependency_overrides[get_gateway_provider] = (lambda g: lambda: (lambda: g))(gw)
    t = client.post("/ask", json={"query": query, "audio": audio}).json()
    tool = next((s for s in t["steps"] if s["step"]["kind"] == "tool"), None)
    print(f"{query}\n  tool: {tool['step']['tool'] if tool else 'none (text route)'}")
    print(f"  measured: {tool['output'].split(' (16-bit')[0] if tool else 'no audio measurement'}")
    print(f"  provider calls: {len(provider.calls)} | {t['status']}: {t['answer']}\n")
'@ | py -
```

## Compute budget (Day 3)

The router allocates a budget to every plan (`plan.budget`), and the executor enforces it on every model call. These are hackathon defaults that can be tuned, not measured optimal values:

| Routed request | Max model calls | Max output tokens per call | Max output tokens per request |
|---|---|---|---|
| easy, ordinary risk | 2 | 128 | 256 |
| medium, ordinary risk | 2 | 256 | 512 |
| hard, or high risk (verification planned) | 3 | 512 | 1,024 |

- **A model call** is one logical `Gateway.generate`. HTTP retries inside the provider (429/5xx) are part of that same call. Retrieval and calculator steps use no model calls. Spare calls are kept for Day 4 verification and escalation, and nothing makes a call just to use them up.
- **Before each call:** at least one call and one token must remain. `max_tokens = min(per-call cap, request tokens remaining)`, and that value is what the provider receives (`step.max_tokens`). If nothing remains, the call is blocked without reaching the provider, `status` is `budget_exhausted`, and `stop_reason` names the limit.
- **Accounting (`trace.budget`):** every attempted call counts once, including failures. The call's cap is reserved *before* the gateway is invoked. It is reconciled to the reported count only when a successful result reports a **positive** output-token count. A reported 0 can't be told apart from missing usage (the gateway reports 0 when the provider gives none), so it keeps the whole reservation and adds 0 to `output_tokens_reported`. A failed call, one with `null` usage, or one where the gateway raises (even after the provider returned) also keeps the whole reservation. In that last case `step.max_tokens` still shows the cap that was sent. `output_tokens_reported` (measured) and `output_tokens_charged` (counted against the allowance) are kept separate, and `step.output_tokens` is always the provider's figure.
- Time and dollar budgets (`budget_ms`, `budget_usd`) stay unset until live latency and prices have been measured.
- Day 4 verification and Day 5 regeneration both call `neuroroute.budget.generate_within_budget(gw, trace.budget, tier, messages)`, so they draw on the same request budget. The limits are ceilings, not targets.

### Answer length

The table above is the **Auto** default for lookups and calculations. `POST /ask` takes an optional `answer_length`, and the router (`neuroroute/router.py`, `answer_cap` and `budget_for`) is the only place that turns it into token caps:

| `answer_length` | Answer cap per attempt | Request total (easy route) | Prompt |
|---|---|---|---|
| `brief` | 128 | 256 | asks for one to three sentences |
| `auto` (default, or omitted) | the table above; **at least 512** when the question asks for an explanation, a story or a walkthrough ("why", "explain", "describe", "story", "walk me through", "step by step", "how does…") | 256, or 1,024 for such questions | unchanged |
| `detailed` | 2,048 | 4,096 | asks for developed paragraphs where the question calls for them; a simple fact or number still gets a short answer |

- **Same cap on a retry.** An escalated attempt gets the same answer cap as the first, so a Detailed draft cut off at 2,048 tokens is retried with 2,048, and only a complete draft is released. Total = calls × answer cap, so two full attempts fit.
- **Verification keeps its own cap.** On a high-risk route the verifier call keeps the route's 512-token cap (`plan.budget.max_tokens_per_verify_call`), and the total reserves it: Detailed high-risk is 2 × 2,048 + 512 = 4,608.
- **Never a bigger model or more tools.** The answer length changes only token caps and the prompt; the estimate, tier, steps and tools stay the same.
- **Formats win.** When a tool fixes the answer format (the audio "Louder half: …" verdict line), no length instruction is added.
- **Cost.** A longer cap only permits more output; you pay for the tokens the model actually writes. A Detailed answer usually writes more, so it usually costs more.
- The applied mode is in `plan.answer_length`, and the caps in `plan.budget`.
- **Benchmark.** `scripts/benchmark.py` routes the adaptive arm with `auto` (recorded in the run's meta as `adaptive_answer_length`). Auto never exceeds the always-large baseline's 512-token per-call cap, but for explanation-style questions the adaptive arm may now spend up to 1,024 output tokens across two calls, against the baseline's one call of 512.

Offline demo (the provider is a fixture that reports 40 output tokens per call):

```powershell
@'
from fastapi.testclient import TestClient
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

class FixtureProvider:  # OFFLINE FIXTURE: records max_tokens, reports 40 output tokens
    seen = []
    def complete(self, model, messages, *, max_tokens, temperature):
        FixtureProvider.seen.append(max_tokens)
        return ProviderReply("[offline fixture reply]", 120, 40)

gw = Gateway(FixtureProvider(), Settings(groq_api_key="offline-fixture"))
app.dependency_overrides[get_gateway_provider] = lambda: (lambda: gw)
client = TestClient(app)
for q in ["Who painted the Mona Lisa?", "Is it safe to take ibuprofen with warfarin?"]:
    FixtureProvider.seen.clear()
    t = client.post("/ask", json={"query": q}).json()
    m = next(s for s in t["steps"] if s["step"]["kind"] == "model")
    b, lim = t["budget"], t["budget"]["limits"]
    print(q)
    print(f"  tier={m['step']['tier']}  allocated: {lim['max_model_calls']} calls, {lim['max_tokens_per_call']}/call, {lim['max_output_tokens']}/request")
    print(f"  provider saw max_tokens={FixtureProvider.seen}  fixture output tokens={m['output_tokens']}")
    print(f"  used: {b['model_calls_used']} call(s), {b['output_tokens_charged']} tokens charged | remaining: {b['model_calls_remaining']} call(s), {b['output_tokens_remaining']} tokens")
    print(f"  status={t['status']}  steps={[s['status'] for s in t['steps']]}\n")
'@ | py -
```

## Confidence check and verifier (Day 4)

After generation, `confidence.assess(trace, attempt)` decides whether one draft is ready (with no `attempt`, it checks the latest draft). It uses only the draft, the completed step outputs, the retrieved source IDs and the verifier's verdict. It never uses benchmark answers, answer length, confident wording, or which tier produced the draft. The result goes in `trace.assessment` (score, threshold, decision, reasons) and `trace.confidence`.

**The score is a hackathon heuristic, not a probability.** It starts at 0.5, meaning a non-empty draft with no independent evidence either way. Each check adds or subtracts a fixed weight, and the result is clamped to 0–1. A score of 0.8 means "several independent checks agreed", not "80% likely correct".

| Check | Weight | Override? |
|---|---|---|
| the draft's **final claim** equals the calculator result (`4350` = `$4,350`) | +0.3 | |
| the final claim differs, even if the right number appears in earlier working | −0.4 | escalate |
| no single final claim (alternatives like "724024 or 724025", several unlinked numbers, or an approximation with fewer than 2 decimals) | −0.2 | escalate |
| cites a retrieved source ID | +0.1 | |
| no citation (noted; a citation only *supports* claims, it doesn't prove them) | 0 | |
| cites a source ID that wasn't retrieved | −0.3 | escalate |
| verifier: supported / contradicted / insufficient_evidence | +0.2 / −0.4 / −0.2 | negative verdicts escalate |
| verification required but malformed, failed, blocked or unavailable | 0 | withhold |
| ordinary question with no tool or retrieval | 0 | "no independent evidence" noted; accepted on one call |

The answer is **accepted** only if the score is at least 0.5 and no override applies. A supported verdict cannot override a calculator contradiction.

- **Final claim (plain arithmetic):** the last sentence that contains a number. Earlier sentences are treated as working and never override it. In that sentence, the last number after a conclusion phrase ("answer", "total", "is", "=", …) wins; otherwise the sentence must state exactly one number. A number named as an identifier ("reference number 724024", "order #12") is ignored.
- **Final claim (money word problems):** when the calculator's result is a money amount (`total = $265 (…)`, `$1,450 × 3 = $4,350`), `neuroroute/money_claims.py` reads the draft's final payable amount instead. Every number gets a role from its unit and the words next to it: final amount ("the total is", "pays", "amount due", "… gives", "after the discount", "Answer:"), subtotal ("subtotal", "original", "before the discount"), discount or coupon, rate ("per month", "each"), fee or tax, arithmetic operand, parenthetical working, ruled-out value ("not $30"), count or period ("9 months"), percentage, or identifier ("membership number 265", "#265"). An amount followed by more arithmetic in its sentence is intermediate ("That is $24, minus the $5 coupon gives $19" claims 19); an explicit correction replaces earlier amounts; two different final amounts, alternatives, a range, or an approximate or tentative final amount leave the claim **unresolved**, which escalates under the usual bounded policy. The reader never sees the calculator's value, so no number is chosen because it matches it (`tests/test_money_conclusions.py` holds each draft fixed while the calculator value changes).
- **Range counts:** when the calculator returned `count = N (…)`, the input domain, the rule's divisors or digit ("divisible by 4 or 6", "the digit 7") and the number of integers examined ("examined all 200 numbers") are set aside before the final claim is read. So "… divisible by 4 or 6 is **56**. (The tool examined all 200 numbers.)" claims 56, with no false alternatives. What a range describes is read from its whole clause before it is set aside; the claim is extracted first and only then compared with the calculator, so matching the calculator value or the input endpoints never decides which number is read. A range is the input domain when it opens the sentence as context for a main clause that states the count ("Between 1 and 60 inclusive, 16 integers qualify" claims 16, so "… 15 integers qualify" is rejected because 15 differs from 16). It is also the domain when it follows a noun naming the integers counted ("Exactly 1 integer from 1 to 6 inclusive qualifies", "all 60 numbers from 15 to 74"), unless the clause says the answer *is* those integers ("The possible answers are integers between 2 and 6"). A count of them is still a count: "The answer is the number of integers from 1 to 60 that qualify, which is 16" claims 16, and the same sentence ending "which is 15" is rejected because 15 differs from 16. "Inclusive", "range" and "interval" are not evidence of the domain, and answer wording ("the range of possible answers is between 2 and 6") marks the answer. Explicit revision wording before "from A to B" makes it a revision, even with a pronoun ("I revise it from 1 to 6"), and its new value is the claim. Any other range leaves the count unresolved and escalates, including "the final count is between 1 and 6", "It is between 1 and 6 inclusive" and an opening range with no plain count after it ("Between 2 and 6, I would say", "Between 15 and 17, 16 is most likely"). The claim is read from the end of the draft. The sentence that states the count must state it definitely: "I think 16 integers might qualify" or "Perhaps 16 integers qualify" is tentative and escalates. Uncertainty before that sentence is resolved by it ("I initially thought 15 might qualify. After checking, exactly 16 integers qualify." claims 16). A later sentence that only describes the integers ("No other numbers between 1 and 60 qualify") leaves the earlier count standing, but a later sentence that puts it in doubt ("Other integers from 2 to 6 might also qualify", "I am not certain of this count") leaves it unresolved. An explicitly recalled guess is history, wherever it appears: "There are 15 such integers. I first guessed 16." claims 15 and is rejected because 15 differs from 16, "I first guessed 15, but after checking I get 16." claims 16, and "I first guessed 16." alone states no current count and escalates. A later count never silently replaces an earlier, different definite count. "There are 15 such integers. There are 16 such integers." is unresolved in either order, and so is any trailing 16 after a definite 15 ("My guess was 16", "Earlier I said 16"). The later count stands only when wording before it says it replaces the earlier one: a revision ("I revise my answer to 16" claims 16; "… to 15" is rejected because 15 differs from 16) or a concluding marker ("Therefore", "After checking", "In total"), and never when the sentence looks back at an earlier attempt ("Overall, my first attempt said 16"). "Actually" and "final" are not treated as replacing wording, so "My final answer is 16" after a definite 15 escalates. Agreeing restatements ("There are 16 such integers. In total, 16 qualify.") are accepted, and the range, divisors and population examined are never counted as competing answers. A count the draft rules out is never its answer, whatever word introduces it: "There are 15 such integers. So 16 is impossible." claims 15 and is rejected because 15 differs from 16, "There are 16 such integers. So 15 is impossible." and "The count is not 15. Exactly 16 integers qualify." claim 16, "The count cannot be 16." alone states no count, and "Exactly 16 integers qualify. The count cannot be 16." both states and rules out 16, so it is unresolved. Negation of anything other than a number ("not divisible by 5") describes the integers and denies no count. In none of these cases does the check fall back to an earlier number. A wrong stated count is still rejected when the right number appears as an endpoint or divisor. "Either 18 or 20" stays ambiguous, and a reply that only repeats the range or population states no count.
- **Approximate results** (`≈`) are compared at the precision the calculator shows. For 24 ÷ 7 ≈ 3.4285714286, both `3.43` (rounded) and `3.428571428571…` (rounds to the displayed value) agree, while `3.52` does not. A draft of any length is safe. If the check itself raises, `/ask` still returns HTTP 200 with status `failed`, assessment decision `withhold`, and a `stop_reason` beginning "confidence check failed:". The draft and usage are kept, and the answer stays empty. `needs_escalation` is reserved for a completed check whose decision is `escalate`.

| Decision | What happens next | `answer` | `draft` |
|---|---|---|---|
| accept | stop: `complete` | the draft, unchanged | |
| escalate | regenerate one tier up (Day 5); if impossible, stop: `needs_escalation` or `budget_exhausted` | empty unless a replacement is accepted | latest rejected draft |
| withhold | stop: `failed`, `budget_exhausted` or `awaiting_verification`; never regenerates | empty | kept |

`escalations` stays 0 until a regeneration call actually happens.

**Verifier:** for a high-risk plan, the planned `verify` step makes **one** call through `generate_within_budget` on the **same request ledger**. It goes to a tier whose *configured model ID* differs from the primary's; a large primary prefers medium, then small. The verifier gets the question, the delimited draft, and the sources and tool results as material to assess, and must reply with `{"verdict": "supported"|"contradicted"|"insufficient_evidence", "reason": "..."}`. The **whole** trimmed reply must be that one JSON object: any commentary, example text, code fence or second object makes the verdict malformed. A malformed reply or a provider failure fails the step and a blocked budget stops it; in all three cases the draft is kept and never released. The step records the verifier's tier, model, cap sent, tokens, estimated cost and latency.

Offline demo (scripted fixture replies, verdict and usage). The wrong arithmetic draft now gets a scripted correction, because a rejection triggers one regeneration (Day 5). The printout shows the final check; each attempt's own check is in its model step's `assessment`.

```powershell
@'
from fastapi.testclient import TestClient
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply

class Scripted:  # OFFLINE FIXTURE: one scripted reply per call, 30 output tokens each
    def __init__(self, *replies): self.replies, self.models = list(replies), []
    def complete(self, model, messages, *, max_tokens, temperature):
        self.models.append(model)
        return ProviderReply(self.replies.pop(0), 100, 30)

client = TestClient(app)
cases = [("What is 1847 * 392?", ["724024"]),
         ("What is 1847 * 392?", ["724025", "724024"]),
         ("Is it safe to take ibuprofen with warfarin?",
          ["No - combining them raises bleeding risk.", '{"verdict": "supported", "reason": "fixture verdict"}'])]
for q, replies in cases:
    prov = Scripted(*replies)
    gw = Gateway(prov, Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = (lambda g: (lambda: (lambda: g)))(gw)
    t = client.post("/ask", json={"query": q}).json()
    a, b = t["assessment"], t["budget"]
    shown = f"answer={t['answer']!r}" if t["status"] == "complete" else f"draft={t['draft']!r} (answer withheld)"
    print(q, "->", t["status"], "|", shown)
    print(f"  confidence={a['score']} (heuristic, threshold {a['threshold']}) decision={a['decision']}")
    for r in a["reasons"]: print("   -", r)
    print(f"  models called: {prov.models} | calls used {b['model_calls_used']}/{b['limits']['max_model_calls']}, tokens left {b['output_tokens_remaining']}\n")
'@ | py -
```

### Evidence labels and the opt-in fact policy

Every assessment now carries `evidence`, which says what backs the draft. It is descriptive and never changes a decision:
`tool_evidence` (a calculator, pixel or RMS result matches), `retrieved_evidence` (the draft cites a retrieved source, or a reference check supports it), `model_cross_check` (another model agreed; agreement is not proof), `unverified_model_knowledge` (released with nothing checking it) and `insufficient_information` (rejected, withheld or unsettled).

**Audit of the default.** A direct answer with no tool, source or verifier evidence scores 0.5, which equals the threshold, so the first draft is released whatever it says (`tests/test_fact_policy.py::test_default_still_releases_an_unchecked_fact_but_labels_it`). That stays the default.

`NR_FACT_POLICY=bounded_checks` (default `off`, EXPERIMENTAL, read per request, recorded as `plan.fact_policy` only when on) adds deterministic rules from `neuroroute/reliability.py`:

| Case | What happens |
|---|---|
| a biography name matches several references, or only part of a name | `needs_clarification` listing the candidates; no model call |
| a biography with no reference | one cross-check by the cheapest model other than the drafter; "supported" → `model_cross_check`, otherwise withheld as `insufficient_information` |
| arithmetic the calculator could not read | the same single cross-check |
| a time-sensitive question ("current", "latest", "population of"…) | the drafter is asked to date its information; the reasons say it may be out of date; no second call (another model is just as stale) |
| a direct answer that says it is not sure, or gives two different answers | withheld as `insufficient_information`, not regenerated |
| a document that is not in the local corpus | unchanged: the retrieval step fails, no answer, no invented source |

At most **one** extra call per request, only in the two cross-check cases, and only when the request's own budget still has a call for it (`budget.next_call_cap`); otherwise the step is recorded as skipped ("not cross-checked") and nothing is spent. Ordinary questions make no extra call.

### Knowledge-aware adaptive inference (EXPERIMENTAL, reliable profile)

Reasoning difficulty, safety risk and **knowledge dependency** are separate axes. "Which element has the symbol Fe?" is easy (no reasoning) and low-risk, but its answer depends on stable factual knowledge that a small model can get wrong. Three opt-in pieces act on that. None of them changes the standard or optimized profiles.

**1. Knowledge-dependency estimate** (`neuroroute/knowledge.py`; recorded as `estimate.knowledge` on every trace).
- **Kinds:** `computable`, `supplied_context`, `stable_fact`, `named_entity`, `historical`, `scientific_technical`, `time_sensitive`, `ambiguous_factual`, `external_evidence`, `open_ended`, plus secondary kinds.
- **Recorded for each question:** whether evidence is required, the evidence route (`tool`, `supplied_context`, `trusted_reference`, `cross_check`, `clarification`, `unavailable`, `none`), the prior uncertainty, the rule hits (`signals`) and a one-line reason.
- **How it decides:** deterministic regex and structure rules only, local, sub-millisecond. There is no ML classifier and no question-specific entries.

**2. Trusted local references** (`neuroroute/tools/facts.py`, plan tool step `trusted_reference`). These are complete collections with provenance, built by `scripts/build_reference_data.py` from the downloaded sources:

| Collection | Source | Coverage |
|---|---|---|
| `data/references/elements.json` | PubChem Periodic Table (NCBI/NIH), retrieved 2026-12-06; NCBI places no restrictions on reuse | all 118 elements: number, symbol, name (U.S. spellings) |
| `data/references/units.json` | NIST SP 811 Appendix B.8/B.9 and footnotes (U.S. Government work); SI prefixes from the SI Brochure | 37 units: length, mass, volume, area, speed, time, temperature; exact factors flagged from NIST boldface |

- **Lookups:** forward and reverse (symbol ↔ name ↔ atomic number; unit → unit), with exact matching and normalised matching. A lower-case symbol is matched but marked as an assumption.
- **Ambiguity is asked about, not guessed:**
  - "CO" could be carbon monoxide or cobalt;
  - "ton" could be a short or metric ton;
  - "ounce" could be weight or volume.
- **Not found or incompatible** (`Qz`, kilograms → meters): nothing is claimed, and the model path applies.
- **Assumptions are recorded:** a bare "gallon" is read as the U.S. gallon.
- **Offline:** no network access at any point.

The draft is compared with the record:
- entities by the first non-negated name or symbol;
- numbers at the draft's own precision.

A match is `retrieved_evidence`; a contradiction or an unclear answer is rejected and regenerated.

**3. Bounded factual verification** (`NR_FACT_POLICY=knowledge_checks`, `neuroroute/factcheck.py`). This applies to a factual question that no trusted record backs (stable fact, named entity, historical or scientific). The planner reserves **one** extra call in the request budget. After the draft, the cheapest model other than the drafter's answers the question **on its own**. It never sees the draft, which avoids anchoring. Conservative rules then compare what the draft **asserts** with the independent answer. Text the draft does not assert never counts as agreement:
- negations and rejected alternatives ("1991, not 1989", "X rather than Y", "not X but Y", "neither X nor Y");
- misconceptions and withdrawn answers ("many people think X", "earlier I said X");
- comparison objects ("taller than Y");
- anything before a correction ("actually", "or rather").

Further rules:
- An explicit final-answer marker takes precedence.
- Numbers repeated from the question are not claims.
- Numbers compare with their units and at the precision shown.
- When the draft asserts several candidates, the clause bound to the question's own predicate is the conclusion ("built in 1961 … fell in 1989" answers "when did it fall?").

| Outcome | Rule | Result |
|---|---|---|
| agree | the draft's asserted conclusion matches, and nothing asserted competes | released as `model_cross_check` (secondary evidence, never "source-backed") |
| conflict | the draft asserts a different answer, or explicitly rejects the independent one | withheld as `insufficient_information` |
| unsupported | the independent answerer is not certain | withheld |
| inconclusive | hedged, contradictory, approximate, partial, or no clear conclusion | withheld |

- **The check is required.** When no trusted record or retrieved source backs the draft, anything other than agreement withholds it. That includes a check that could not complete:
  - timeout;
  - provider error;
  - malformed or truncated reply;
  - no distinct verifier model, or the same model identity as the drafter;
  - no budget left.

  Success is never assumed. Every attempted call stays charged.
- **Recorded:** `trace.knowledge_verification` holds the requirement, method, outcome, whether the draft was released, and the stop reason. The independent step's `check_outcome` says why it could not complete.
- **No extra call** for arithmetic, unit conversions, supplied context, creative or explanation requests, or time-sensitive and external questions (another model would be just as stale).
- **Unchanged:** high-risk questions keep their mandatory verifier, and `bounded_checks` behaviour is kept.
- **Ambiguous questions:** "Who is the prime minister?" gets a clarification, with no model call.

**Deterministic tool-only completion** (`NR_COMPLETION_POLICY=deterministic`, `neuroroute/deterministic.py`; default `model`). The answer is returned with **zero model calls, zero tokens and $0** when exactly one deterministic source fully answers a single, low-risk question that asks for no explanation. The sources are:
- a whole-question arithmetic expression ("What is 125 times 8?", "18% of 250", "12 squared");
- a range count;
- a money word problem;
- a complete element or unit lookup;
- a red-versus-blue measurement of an attached PNG (`vision_red_blue`);
- a which-half-is-louder measurement of an attached WAV (`audio_half_levels`).

Every answer is validated, and each check is listed in `trace.completion.validation`:
- **Determinism:** the tool is re-run on the same question.
- **Arithmetic:** an independent exact evaluator.
- **Counts:** a closed-form (inclusion-exclusion) recount, or a digit scan.
- **Money:** every step is recomputed.
- **References:** a round trip (symbol, name and number; the converted value converts back) and recorded provenance.
- **Image and audio:** see below.

**Media completion (image and audio).** A media question is completed without a model only when all of these hold. If any one fails, the model path runs as in the other profiles, and `trace.completion_note` gives the reason.
- **One media tool:** the plan used exactly one tool, and it is `vision_red_blue` or `audio_half_levels`. That tool step succeeded and recorded a structured measurement (`MediaMeasurement`). Answers are built from these numbers, never from tool or model text.
- **A supported question:** the question is a single question (no second part such as "and why?"), asks for no explanation, and uses only a closed vocabulary of comparison words. Any digit, symbol or extra word, or a missing comparison ("red or blue", "which half … louder"), falls back to the model. For example, "Does red or blue cover more of this image by more than 10%?" falls back, with the reason naming the number.
- **Internal consistency:** for images, red + blue + other + transparent = width × height. For audio, 2 × frames per half (+1 for an odd middle frame) = frames, the energies are non-negative, and the RMS values match the energies. In both cases the verdict matches the rule.
- **Independent recount:** images are recounted per pixel with numpy array comparisons, not the tool's colour histogram. Audio is re-parsed with its own RIFF chunk walk (`struct`) and numpy energies. Each count and the verdict must match exactly.
- **Determinism:** the tool is re-run on the same bytes and must give the same measurement.
- **The answer restates the measurement:** the released sentence is parsed back. Images use the same colour reader as the confidence check. The parsed verdict must equal the measured one.

The released answer is one sentence with the numbers, for example "Red covers more of the image, with 6 red pixels compared with 3 blue pixels." or "The second half is louder. Its RMS amplitude is 4,000 compared with 200 in the first half." A tie, no red or blue pixels, equal halves and silence each have their own sentence. The trace shows the model step as skipped, records the local validation time in `trace.completion.local_ms`, and carries the measurement on `trace.completion.measurement`. The standard and optimized profiles still make one model call for these questions, unchanged.

Otherwise the model path runs as before, and `trace.completion_note` says why it was not completed deterministically.

**Provider errors** (`neuroroute/models/provider_errors.py`). A failed call records:
- the HTTP status;
- the provider's error type, code and sanitized message (at most 300 characters, with credential-like strings redacted);
- the request id;
- the model and the token cap.

Headers, prompts and model text are never recorded. Failures are classified as `auth_permission`, `invalid_parameters`, `unsupported_model`, `rate_limit`, `temporary`, `timeout`, `content_refusal` or `unknown`.
- **Only `unsupported_model` is recoverable.** It gets one fallback to another configured model, within the same budget, recorded as a trigger. A verify step keeps a model distinct from the drafter.
- **Never retried unchanged:** a 4xx (other than a 429 rate limit) is never resent.
- **Never routed around:** an unexplained 400, an auth error or a refusal.

The observed gpt-oss-120b HTTP 400 in the frozen 12-question run had no captured error body. It is therefore classified `unknown`, which is deliberately not recoverable.

**Live Ask.** **Why this route?** adds these rows:
- Knowledge dependency;
- Evidence required;
- Evidence obtained;
- Deterministic or model;
- Verification method;
- Remaining uncertainty.

A zero-call answer names its source, and the path shows "Deterministic answer (no model call)". The visual style is unchanged.

**Tests:** `tests/test_knowledge_aware.py` (unit), `tests/test_knowledge_aware_scenarios.py` (61 scripted end-to-end scenarios, including Fe → scripted "Copper." with its inverse and element controls) and `tests/test_provider_errors.py` (mocked HTTP responses).

## Automatic escalation and termination (Day 5)

`/ask` doesn't stop at a rejected first draft. After the planned steps run, `execute()` loops: **check → accept, terminate, or regenerate one tier up**, all inside one request.

- **Trigger:** only a *completed* check with decision `escalate`. An accepted answer stops at once. Provider, tool and verifier failures, a malformed verdict, a raised check and unavailable verification keep their own outcomes and never regenerate.
- **Next tier:** small → medium → large, skipping any tier whose configured model ID has already drafted for this request. At large, or when no higher distinct model exists, the request stops and the draft is withheld.
- **Same budget:** the regeneration goes through `generate_within_budget` on the **same ledger**. Easy and medium requests allow 2 calls in total; hard and high-risk requests allow 3, and the verifier's call counts too. A blocked call reaches no provider.
- **Nothing is redone:** retrieval, the calculator and the estimator are not rerun, and `execute()` is not called again. The retry prompt has the original question, the same passages and tool outputs, the rejected draft delimited as *material to correct*, and the check's reasons. Benchmark answers are never used.
- **Each draft gets its own check:** every model step carries `attempt` (0 = planned, 1+ = regeneration) and its own `assessment`. A verify step only counts for the draft with the same `attempt`, so an old verdict can never approve a new draft. If the plan has a verify step, every replacement is verified again. Under current routing a high-risk primary already runs at large, so a negative verdict there terminates.
- **`escalations`** counts regeneration calls that reached the gateway, including failed ones. A blocked call, a skipped duplicate model, or a verifier call adds nothing.
- **The plan stays as the initial route.** Added steps appear only in `trace.steps`.

Every trace `/ask` returns is terminal. `stop_code` says why:

| `status` | `stop_code` | `answer` | `draft` | Meaning |
|---|---|---|---|---|
| `complete` | `accepted` | accepted draft, formatting kept | empty | the latest draft passed; earlier rejected drafts stay on their model steps |
| `needs_escalation` | `no_stronger_model` | empty | latest rejected draft | the check still says `escalate`, but no higher tier has an unused model |
| `budget_exhausted` | `budget_exhausted` | empty | latest draft | a needed primary, verifier or regeneration call was blocked |
| `failed` | `step_failed` | empty | latest successful draft | a step or provider failed, or the verdict was malformed; a failed regeneration keeps the prior draft |
| `failed` | `check_failed` | empty | kept | the confidence check raised |
| `awaiting_verification` | `verification_unavailable` | empty | kept | no distinct verifier model |
| `failed` | `answer_withheld` | empty | kept | the check withheld the draft for another recorded reason |

**When both reasons apply, "no stronger model" wins over "budget exhausted".** The tier check comes first because more budget couldn't have helped. `needs_escalation` keeps its meaning as the assessment signal: the final draft still needed escalation, and none was possible.

**Reading a trace:**

| Question | Where to look |
|---|---|
| What caused the retry? | the regeneration step's `trigger` (which attempt, tier and model were rejected, and why) |
| Which model ran next? | that step's `step.tier`, `model`, `max_tokens`, tokens and `cost_usd`; metrics live only on steps, so totals are counted once |
| Which draft was accepted or withheld? | `answer` or `draft`, plus each model step's `assessment`; the top-level `assessment`/`confidence` describe the accepted attempt, or else the last completed rejection |
| Why did processing stop? | `status`, `stop_code`, `stop_reason` |

Offline demo: the same arithmetic question in three scenarios. The model replies are **scripted fixtures**; the estimator, router, calculator, executor, check and budget are real.

```powershell
@'
from fastapi.testclient import TestClient
from neuroroute import api
from neuroroute.api import app, get_gateway_provider
from neuroroute.config import Settings
from neuroroute.models.gateway import Gateway, ProviderReply
from neuroroute.tools.calculator import calculate

class Scripted:  # OFFLINE FIXTURE: scripted model replies, 30 output tokens each
    def __init__(self, *replies): self.replies = list(replies)
    def complete(self, model, messages, *, max_tokens, temperature):
        return ProviderReply(self.replies.pop(0), 100, 30)

runs = 0
def counted_calculator(query, passages):  # the real calculator, counted
    global runs; runs += 1
    return calculate(query, passages)
api.TOOLS["calculator"] = counted_calculator

client = TestClient(app)
Q = "What is 1847 * 392?"
for label, replies in [("correct first answer", ["724024"]),
                       ("successful correction", ["724025", "724024"]),
                       ("two wrong answers", ["724025", "724026"])]:
    runs = 0
    gw = Gateway(Scripted(*replies), Settings(groq_api_key="offline-fixture"))
    app.dependency_overrides[get_gateway_provider] = (lambda g: (lambda: (lambda: g)))(gw)
    t = client.post("/ask", json={"query": Q}).json()
    print(f"{label}: fixture replies {replies}")
    for s in (s for s in t["steps"] if s["step"]["kind"] == "model"):
        decision = s["assessment"]["decision"] if s["assessment"] else "-"
        print(f"  attempt {s['attempt']}: {s['step']['tier']:6} {s['status']:16} draft={s['output']!r:10} decision={decision}")
    b = t["budget"]
    print(f"  calculator runs={runs}  escalations={t['escalations']}  "
          f"budget used {b['model_calls_used']}/{b['limits']['max_model_calls']} calls, "
          f"{b['output_tokens_charged']}/{b['limits']['max_output_tokens']} tokens")
    shown = f"answer={t['answer']!r}" if t["status"] == "complete" else f"answer withheld, draft={t['draft']!r}"
    print(f"  status={t['status']}  stop_code={t['stop_code']}  {shown}")
    print(f"  stop_reason={t['stop_reason']}\n")
'@ | py -
```

Output (fixture data):

```text
correct first answer: fixture replies ['724024']
  attempt 0: small  ok               draft='724024'   decision=accept
  calculator runs=1  escalations=0  budget used 1/2 calls, 30/256 tokens
  status=complete  stop_code=accepted  answer='724024'
  stop_reason=None

successful correction: fixture replies ['724025', '724024']
  attempt 0: small  ok               draft='724025'   decision=escalate
  attempt 1: medium ok               draft='724024'   decision=accept
  calculator runs=1  escalations=1  budget used 2/2 calls, 60/256 tokens
  status=complete  stop_code=accepted  answer='724024'
  stop_reason=None

two wrong answers: fixture replies ['724025', '724026']
  attempt 0: small  ok               draft='724025'   decision=escalate
  attempt 1: medium ok               draft='724026'   decision=escalate
  attempt 2: large  budget_exhausted draft=''         decision=-
  calculator runs=1  escalations=1  budget used 2/2 calls, 60/256 tokens
  status=budget_exhausted  stop_code=budget_exhausted  answer withheld, draft='724026'
  stop_reason=escalation to large blocked: model-call limit reached (2/2 calls used); latest draft (attempt 1) rejected: arithmetic mismatch: draft concludes 724026 but the calculator gave 724024 (the final numeric sentence states one number)
```

## Keyless operation (no API key)

The live provider is created only when a request genuinely needs a model call. Planning needs only the model specifications, not the key. Under the `reliable`, `scoped` and `scoped_checked` profiles, these requests are answered locally with **0 model calls and $0, with no `GROQ_API_KEY`**:

- explicit arithmetic ("What is 17 * 23?")
- supported range counting ("How many integers from 21 to 35 inclusive are divisible by 7?")
- trusted element references ("Which element has the symbol Fe?")
- supported unit conversions ("How many meters are in 3 feet?")
- PNG red-versus-blue comparisons
- WAV "which half is louder" comparisons (non-musical test recordings)
- deterministic clarifications ("Can you compare these?")

How it behaves:
- **A request that needs a model** gets HTTP 503 with a message naming the key. Nothing is sent and no reply is ever invented.
- **Invalid input** is still 422.
- **The `standard` profile** has no deterministic completion, so without a key its requests still get 503.
- **The dashboard** labels a local answer "Answered without a model call", never as a live model execution.
- **Tests:** `tests/test_keyless.py` checks all of this with no key, no `.env` value and the network blocked, including concurrent requests.

```powershell
py scripts/launch.py all --profile reliable     # works without a key for the requests above
```

## Live development checks (not the published benchmark)

The published benchmark results are the preregistered paired runs shown on the Benchmark and Policy progression pages, for the `standard`, `optimized` and `reliable` configurations. The checks below are **separate, small development checks**. They ran one live run per question, on questions chosen to probe specific failures, so they are **not** general accuracy claims and are not combined with the benchmark. Grading used regex rules frozen before any call, and each run was reconciled independently from its saved traces and transport-level request log.

| Check | Questions | Result | Wrong releases |
|---|---|---|---|
| `reliable` vs `scoped`, paired (code 0a26cd4) | 8 fresh | reliable 3 correct / 3 complete; scoped 5 / 4; scoped costs 26% more | 0 / 0 |
| `scoped_checked` (before the 512 list check) | 6 (3 repeats, 3 fresh) | 5 correct and complete; WW2 withheld (list check cut off at 256) | 0 |
| `scoped_checked` (512 list check) | 3 (2 repeats, 1 fresh) | UN Security Council and planets-with-rings complete; WW2 withheld (extra participants, unverified) | 0 |

Repeated questions across different runs are historical comparisons, not paired results. The held-out evaluation set was not used.

## Evaluation dataset

The benchmark's frozen inputs and answer keys. This is the dataset only; no benchmark results yet.

| Path | What it is |
|---|---|
| `data/eval/questions.jsonl` | 100 scored questions: 60 `dev`, 40 `heldout`; easy 34 / medium 33 / hard 33 |
| `scripts/validate_eval.py` | structural checks plus an independent recomputation of every answer key (standard library only; never imports `neuroroute`) |
| `data/eval/scoring_examples.jsonl` | acceptance cases (dev rows only) that the future scorer must reproduce: `{"row", "reply", "expected": "correct"/"incorrect", "why"}` |
| `tests/test_eval_dataset.py` | the validator catches duplicate IDs, missing sources, bad answer shapes, split leakage, non-object lines and wrong keys |
| `data/questions.jsonl` | the six original seeds, unchanged; development history only, never scored |

```powershell
py scripts/validate_eval.py
```

It prints the composition and ends with `VALID` (exit 0) or the list of errors (exit 1). Every nonblank line is a record. Invalid JSON, or a valid JSON value that isn't an object (such as `null`, an array or a number), is reported with its line number, counts toward the 100-row total, and makes the run fail.

**Row schema** (one JSON object per line; unknown fields are rejected):

| Field | Meaning |
|---|---|
| `id` | stable; `dev-…` or `ho-…` matching `split` |
| `split` | `dev` or `heldout` |
| `question` | the only text sent to a pipeline |
| `difficulty`, `task`, `family`, `capabilities` | descriptive metadata; never part of the prompt or the score. `family` is the leakage group |
| `answer_type`, `answer` | `number` (a plain decimal string such as `"4350"` or `"17.20"`) or `text` (a short phrase) |
| `unit`, `tolerance` | numbers only. `unit` is a measurement unit or a count noun from the validator's vocabulary (`MEASUREMENT_UNITS`, `COUNT_NOUNS`). `tolerance` is set only where a rounded value is justified (one row: √2 to 3 decimals) |
| `aliases`, `confusers` | text only. `aliases` are accepted variants; `confusers` (required) are plausible wrong answers |
| `sources` | `file.md#section` IDs that resolve to the corpus section holding the evidence (corpus rows only) |
| `check` | how the key is recomputed: `expr` (exact arithmetic), `search` (brute force; puzzles must have one answer), `source` (verbatim quote and facts from the cited section, then `expr`/`search`), or `manual` (general knowledge, with a review note) |

**Split policy:**
- Template families, number-swapped templates (detected by fingerprint) and corpus sections never cross the split.
- Dev uses `dorm-fees`, `refund-policy` and `library-hours`. Held-out uses `quiet-hours`, `borrowing-limits` and `meal-plan-credit`.
- Held-out items were never run through the router to choose them.

**Scoring contract.** `scripts/score_eval.py` implements it (see "Benchmark scorer" below), and `data/eval/scoring_examples.jsonl` lists the frozen acceptance cases it reproduces. Text is compared case-folded, with accents stripped; units and `$`/`%` are read *before* punctuation is stripped.

*Numbers*:
1. **Find the final numeric claim** in the last sentence that states a number. A number after a conclusion cue wins ("the answer is 110873, not 110837" claims 110873). Alternatives ("110873 or 110874") or several unlinked numbers give no claim, which scores wrong. The size of a population examined ("examined all 200 numbers", "after reviewing all 80 records") is not the claim unless the question asks how many items were examined ("How many records were examined?"). A closing note that gives only that size is skipped. In the sentence before it, each number is judged by its own clause: it counts only if that clause reports an observed result ("we found 18 matches", "there are 18", "the number of … is 18"), does not frame it as a target, estimate or limit ("our target was 20"), and it counts items that meet the asked condition. A subset examined ("in the first 18 records") does not qualify. Nor does a count of the opposite condition: a word the question uses ("match") that appears only negated on one side and only plainly on the other is a conflict. So "We found 18 records with no match" gives nothing for "How many records contained a match?" but 18 for "How many records contained no match?", and "We found 18 records with a match" does the reverse. A negation of something the question does not mention ("We found 18 matches and no errors") does not matter, and a word used both ways ("divisible by 4 or 6 but not divisible by 9") decides nothing. "Our target was 20, but we found 18 matches" gives 18. If no number qualifies, or a reply gives only that size, nothing is credited; "no matches" is never read as 0. A digit or divisor that the question's counting rule names, repeated after the same wording ("contain the digit 7", "divisible by 3 or 5"), restates the question and is not a claim: "95 … that contain the digit 7 at least once number 95" claims 95. So is the position the question asks about, written as a digit ordinal ("What is the 8th term?" → "8th"). So are both endpoints of a range the question names when the reply repeats them as one range phrase ("1–100", "1 to 100", "between 1 and 100" for "from 1 to 100"): "Thus, 47 integers in the range 1–100 are divisible by 3 or 5" claims 47. A lone endpoint ("all 100 integers") is still a claim. A range stated *as* the answer ("the final count is between 1 and 6", "Answer: 1–6") is never a restatement, even when its endpoints are the question's, so it stays ambiguous and an earlier count does not win. A number chosen as the answer that is an endpoint of a range the question does *not* name ("between 18 and 22", "18–22") is a set of possible answers and is not credited. A sentence whose only numbers are the question's range, rule or position states no answer and is skipped; a reply with nothing else ("We need the 5th term.") is not credited. LaTeX inline math is notation, not a parenthetical aside: inside a balanced `\( … \)` the number is read as usual, so "the 8th term is `\( \boxed{383} \)`" claims 383; an unclosed `\(` still opens a parenthetical. A reply that stops mid-calculation (an open `\[` or `\begin{…}` block, or a trailing `=`, `+`, `/`, `,` or LaTeX line break) has no final answer and is not credited, even when its last number equals the key. An explicit final answer is checked the same way: "Final answer: 12 +" is not credited, but unfinished working after a complete one ("Final answer: 12. Check: 3 +") does not erase it.
2. **Check the value.** Commas are ignored, and the value must equal the key, or fall within `tolerance`.
3. **Check the unit attached to that number.** The runner does **not** convert units; the requested unit is required.
   - No unit: the answer inherits the unit the question asks for, so it's accepted. That means a bare number, or one followed by a filler word ("450 in total").
   - Any other word right after the number is an explicit unit when the question asks for a measurement unit, so it can't inherit. "450 yards" and "450 furlongs" are wrong for cm. For unitless and count-noun rows, that word only names what is counted ("47 such integers").
   - A listed spelling of the row's unit (`450 centimeters`, `$17.20`): accepted.
   - Any other measurement unit: fails, even when the quantity is equivalent.

   | Row (key) | Reply | Result |
   |---|---|---|
   | `dev-units-2` (450 cm) | `450` | correct (unit inherited) |
   | `dev-units-2` (450 cm) | `450 centimeters` | correct |
   | `dev-units-2` (450 cm) | `450 meters` | wrong (incompatible unit) |
   | `dev-units-2` (450 cm) | `4.5 m` | wrong (equivalent, but not the requested unit) |
   | `dev-library-hours-3` (60 hours) | `3600 minutes` | wrong |

   Count nouns (`people`, `books`, `coins`, …) only say what is counted, so they never conflict.

*Explicit final answer (numbers and text)*: if the reply has an answer marker ("final answer", "answer is", "answer:"), the rest of that sentence outranks earlier discussion and later checking. A text final answer that names no listed option is wrong. For example, "Canberra is a common guess. My final answer is Perth." is wrong.

*Short text*: score the **selected** answer, not the words that happen to appear.
1. **Find the conclusion.** Take the explicit final answer if there is one; otherwise take the last sentence that mentions any candidate (the answer, an alias or a confuser). If it has a conclusion cue (`so`, `therefore`, `thus`, `answer:`), use only the text after the last cue.
2. **Select one candidate.**
   - The selected candidate is the first candidate in that span that isn't negated (`not X`, `rather than X`, `instead of X`).
   - Comparisons are read by **direction**, relative to the comparative in the question (cheaper/more expensive, faster/slower, earlier/later, older/younger, more/less).
     - "Unlimited is cheaper than Basic" selects Unlimited.
     - "Basic is more expensive than Unlimited" also selects Unlimited.
     - A reversed comparison decides the answer only if it accounts for every listed option. Otherwise, or when the reply names only the opposite extreme ("Unlimited is the most expensive"), the result is `ambiguous`.
   - A disjunction or hedge between candidates (`either X or Y`, `X or Y`, `maybe X`) selects nothing.
3. **Score it.** The answer is correct only if the selection is the answer or one of its aliases. No selection is wrong.

| Row (key) | Reply | Selects | Result |
|---|---|---|---|
| `dev-phone-plans-1` (Unlimited) | `Unlimited is cheaper than Basic.` | Unlimited | correct |
| `dev-phone-plans-1` (Unlimited) | `Basic is cheaper than Unlimited.` | Basic | wrong |
| `dev-phone-plans-1` (Unlimited) | `It could be either Basic or Unlimited.` | none | wrong |
| `dev-phone-plans-1` (Unlimited) | `Basic would cost $38, so Unlimited at $35 is cheaper.` | Unlimited | correct |
| `dev-capitals-1` (Canberra) | `The capital of Australia is Canberra, not Sydney.` | Canberra | correct |

The scorer should log any reply it can't resolve, so the rules can be audited on dev before the held-out run.

**Benchmark scorer.** It sits *outside* the inference path, after inference. Both pipelines use the same function:

```python
from score_eval import score_answer          # scripts/ on sys.path
r = score_answer(row, answer=trace.answer, released=trace.status == "complete")
r.correct, r.answered, r.status, r.reason, r.extracted   # status: correct | incorrect | ambiguous | unanswered
```

- **Unanswered:** `released=False` (a withheld draft, a failed or budget-stopped request), a missing answer or a blank answer gives `answered=False` and `correct=False`. This holds even when the draft held the right value. Keep these rows in the accuracy denominator.
- **Inputs:** the scorer sees only the row and the final answer text. There is no confidence argument, and it never imports `neuroroute`.
- **Ambiguous answers:** a reply with no single answer gets `status="ambiguous"` and a reason starting `ambiguous:`, and counts as answered but incorrect.
- **Dev-only command line:** it runs the frozen examples, or scores one reply against a development row; it refuses held-out rows. No API key is needed.

```powershell
py scripts/score_eval.py; py scripts/score_eval.py --row dev-units-2 --reply "There are 450 centimeters in 4.5 meters."; py scripts/score_eval.py --row dev-phone-plans-1 --reply "Basic is cheaper than Unlimited."; py scripts/score_eval.py --row dev-multiplication-1 --reply "110873" --withheld
```

**How the benchmark should use it:**
- Tune prompts, thresholds and routing on `dev` only. Run `heldout` once per frozen configuration.
- Send only `question` as the user input. No metadata, `check`, keys or hints.
- Give NeuroRoute and the always-large baseline equivalent access to the same corpus evidence and tools.
- Score both against the same frozen keys with the same scorer.
- Accuracy is correct ÷ **all** rows in the split. A failed, withheld, budget-exhausted or escalation-exhausted answer counts as wrong. Coverage (rows with a released answer) and accuracy on answered rows can be reported alongside it.

**Seed audit:**
- **h1's stored key (150 mg) is wrong.** 400 mg × ½² + 200 mg × ½¹ = 200 mg. The seed file is left unchanged.
- h1 and h2 (medical), and the open-ended m2 summary and e2 translation, are not auto-scorable. They stay out of the scored set. `dev-decay-*` carries h1's arithmetic in a nonmedical form.

**Limitations:**
- 100 questions give coarse resolution: on 40 held-out rows, one question is 2.5 points.
- The corpus is tiny (6 sections), so its 30 questions (20 dev, 10 held-out) reuse a few facts, and the held-out set has a single meal-plan item.
- 9 general-knowledge keys are manually reviewed, not computed.
- Selection-based text scoring depends on heuristics (conclusion cues, negation, hedges), so unusual phrasings may still be misread.
- The handbook doesn't state Friday's opening time, so no question depends on it. `dev-library-hours-6` explicitly excludes Fridays.
- Difficulty labels are the author's judgement, not measured.

## Paired benchmark runner

`scripts/benchmark.py` runs both arms on the same deterministic rows (file order, filtered by split, then `--limit` or `--ids`) and scores them afterwards with `score_answer()`. Omit `--limit` for the whole split; an explicit limit must be a positive integer, so 0 or a negative value is rejected before any gateway, call or output directory is created. Only the question text reaches inference.

| Arm | What it runs |
|---|---|
| `adaptive` | The `POST /ask` path: estimate → route → `execute()` (retrieval and tools, primary, verify, confidence check, escalation or termination). It keeps the router's per-request budget policy, and every primary, verifier and regeneration call counts. It releases `trace.answer` only when the status is `complete`. |
| `always_large` | **Always-large with matched tools.** It runs the same estimate → route preprocessing for itself (timed), with the same retrieval and calculator steps, corpus, `SYSTEM_PROMPT` and evidence formatting. The model step is retargeted to the large tier and the verify step dropped. It runs through `executor.execute_unchecked()`, which shares the same planned-step code but makes **no** confidence check, verification or escalation call. It makes one answer-generation call with a budget of 1 call × **512 output tokens** (the adaptive policy's largest per-call cap). A successful reply is released (`complete`, stop code `released_unchecked`), and only the scorer judges it. A preprocessing or model failure stays `failed`. |

Both arms use the gateway default temperature, **0.2**. Latency is `time.perf_counter()` around estimate, route and execute, so scoring and file writes are excluded. A preprocessing failure, provider failure or withheld answer stays a row and counts in the accuracy denominator.

```powershell
py scripts/benchmark.py --limit 12
```

**Options:**
- `--mode offline` is the default and needs no API key. Every reply, token count and cost comes from `OfflineFixtureProvider`, which is **fixture data built only from the prompt**:
  - The small tier's first arithmetic draft is off by one.
  - Larger tiers restate the calculator.
  - Source-only questions get the passage's first sentence.
  - Anything else gets a non-answer.
- `--mode live --confirm-live` uses the Groq gateway.
- `--split heldout` additionally needs `--allow-heldout`.

**Each run writes `runs/<UTC time>-<mode>-<split>-<id>/`** (`runs/` is git-ignored):
- **`results.jsonl`:** one line per question per arm, with:
  - status and stop code, the released answer, and the score (correct, answered, status, reason, extracted)
  - latency, model calls, tiers and models
  - reported input and output tokens, and `output_tokens_charged` (the budget reservation, kept separate)
  - estimated cost (`cost_usd`, `null` if incomplete), `priced_cost_usd`, `unpriced_models`, `usage_unavailable_models`, and escalations
- **`summary.json`:** the mode and fixture flag, split, selected IDs, model IDs, generation settings, code revision and dirty flag, the dataset commit and SHA-256, and per-arm metrics:
  - accuracy over all selected questions, coverage, accuracy when answered, and the count of ambiguous scores
  - mean and median latency
  - calls, tokens and cost
  - paired correctness (both, adaptive only, baseline only, neither)

Any rate with a zero denominator is reported as `"unavailable"`.

**Cost when a call's cost is unknown** (an unpriced model, or a call with usage unavailable):
- **Summary file:** an arm's `cost_usd` is `null`, and `priced_cost_usd` holds its known-cost subtotal. `unpriced_models` and `usage_unavailable_models` say why.
- **Printed table:** it shows `incomplete:<subtotal>+?`, with a note naming the reason and saying that the arms' costs are not comparable.
- **Older runs:** files saved before these fields existed are read as fully priced at their recorded rates.

## Benchmark dashboard

This is a read-only Streamlit view of one saved run: the **Benchmark run viewer** (`/Benchmark_runs`), linked from the bottom of **Performance**. It opens offline: it needs no API key, no FastAPI server, and makes no inference calls when it opens or when you change a selection. It reads only `runs/<run_id>/summary.json` and `results.jsonl`, through `dashboard/benchmark_data.py`.

From the repo root, first create the offline sample. This is fixture data: 5 development questions covering arithmetic, retrieval and wrong released answers:

```powershell
py scripts/benchmark.py --ids dev-multiplication-1,dev-dorm-fees-2,dev-refunds-5,dev-capitals-1,dev-library-hours-1
```

Then open the dashboard (needs `streamlit` from `requirements.txt`):

```powershell
py -m streamlit run dashboard/app.py
```

**What it shows:**
- **Run overview:** run ID, mode, split, question count and code revision, plus an **Offline fixture** banner for fixture runs.
- **Arms side by side** (from the saved summary):
  - correct out of all questions and answered out of all questions
  - median latency in ms
  - estimated total cost. An arm with an unknown-cost call reads "incomplete (known-cost subtotal …; unpriced: … / usage unavailable: …)" and shows a warning that the costs can't be compared; it never reads $0 or a saving.
  - model calls and escalations
  - a paired-correctness chart
- **Question detail:** both arms for one question ID:
  - release status, *separately* from the scorer's verdict
  - the answer, or "No answer released"
  - tiers called in order, calls, escalations, stop code and reason, latency, tokens and estimated cost

**Explore a route** (now **Playground → Offline demo · no backend**; the old `/Explore_a_route` URL still works) runs one demo question live, offline. It uses the same estimate → route → execute code as `POST /ask`, the real local retriever and calculator, and a **scripted model** (`neuroroute/fixtures.py`, labelled "Offline fixture" on the page). Nothing runs until you press **Run example**, and the result is only shown while that question is still selected.

| Example | What you see |
|---|---|
| Simple fact: "Who painted the Mona Lisa?" | One small-model call, accepted ("no independent evidence"), released. |
| Campus handbook: double-room fee for three semesters | Retrieval of `housing.md#dorm-fees`, the calculator line `$1,450 × 3 = $4,350`, then one small-model call that cites the source. The check says "matches the calculator result" and "cites the retrieved source". |
| Arithmetic: "What is 2359 * 47?" | The calculator gives 110873. The small model's draft "110874" is shown as a **rejected draft** with the reason "arithmetic mismatch". The medium model is called ("Why this call happened: attempt 0 … rejected") and its "110873" is released. That's 2 of 2 calls and 1 escalation. |

Each run shows the planned steps and the estimator's reasons, then every executed step with its latency, each draft's confidence check, and the budget (calls and output tokens used against allowed, plus the estimated fixture cost).

**Data checks:** a missing or malformed file, a duplicate arm, or a question missing one arm shows a message naming the problem. An empty `runs/` shows the sample command above. Set `NEUROROUTE_RUNS_DIR` to read runs from another folder.

### Live Ask (your own question, real backend)

**Live Ask** (now **Playground → Ask NeuroRoute**; the old `/Live_Ask` URL still works) sends a question you type to a running NeuroRoute API with `POST /ask` and shows what the backend did. The backend owns routing, the Groq key and inference. The page only sends `{"query": "<your text>", "answer_length": "<brief|auto|detailed>"}`, plus `image` or `audio` when you attach a file, and renders the trace that comes back. The key never reaches the dashboard.

**Text, Image and Audio modes.** Pick a mode above the question. Each mode states what NeuroRoute can measure in it and offers suggested questions. Clicking a suggestion only fills in the question box.
- **Image:** drag in or browse for a **PNG** (at most 1,000,000 bytes, 1,000,000 pixels and 4,096 px per side). The page shows a preview, with small images enlarged and pixels kept sharp. It also lists the dimensions, colour mode, alpha channel, size and a short sha256 fingerprint.
- **Audio:** a mono, 16-bit PCM **WAV** (at most 2,000,000 bytes and 960,000 frames), with a player, sample rate, frames, duration and fingerprint.
- **Checks before sending:** the page checks a file with the same limits as the API before anything is sent. A wrong type, a corrupt file or an unsupported format shows a readable error, and **Ask NeuroRoute** sends nothing.
- **Changing the input:** **Remove attachment** clears the file. Replacing or removing the file, or switching mode, also clears the previous answer and pathway, with a note saying so. An answer is never shown beside a file it was not computed from.
- **Sending:** the file is read only when you press **Ask NeuroRoute**. It goes out once, in that request, and is never retried. The page keeps only a summary (name, size, fingerprint), never the bytes.
- **The result:** for a measured image or recording, the answer view and the pathway's tool inspector show the measurement as bars. For an image: red, blue and other pixels, each with its percentage of the *visible* pixels (the denominator is stated). For audio: the RMS of each half, with frames and sample rate. These come from the tool's structured measurement, never from model text. With the **reliable** profile, a supported question is answered with **0 model calls** (see [Media completion](#knowledge-aware-adaptive-inference-experimental-reliable-profile)). The pathway reads Input → Estimator → Router → Vision/Audio tool → Local validation → Deterministic answer → Released.

Uploads are capped at 2 MB by `.streamlit/config.toml` (`server.maxUploadSize`).

**Answer length** (Brief / Auto / Detailed, default Auto) sits inside the form beside the question. Changing it sends nothing; pressing **Ask NeuroRoute** sends the question and the selected length together, once. Use **Detailed** for an open-ended question where you want several paragraphs (up to 2,048 tokens per attempt). The caps and what they cost are in [Answer length](#answer-length). The result shows the length you submitted, with the answer cap and request budget the backend applied.

> With `GROQ_API_KEY` set for the backend, every press of **Ask NeuroRoute** makes real, billed model calls (up to the request budget: 2 calls for easy and medium questions, 3 for hard). Opening the page, typing and switching pages send nothing. Each press sends exactly one request and never retries.

Open two separate PowerShell windows, both in the repo root.

**Window 1, the API** (reads `GROQ_API_KEY` from the environment or from `.env` beside `requirements.txt`):

```powershell
py -m uvicorn neuroroute.api:app --host 127.0.0.1 --port 8000
```

**Window 2, the dashboard:**

```powershell
py -m streamlit run dashboard/app.py
```

In the browser tab Streamlit opens, click **Playground** in the navigation bar (or **Try NeuroRoute** on the homepage), type a question (for example "What is the capital of Japan? Reply in one sentence.") and press **Ask NeuroRoute**. A spinner shows while the request runs. The result then shows:

- **The outcome, first:**
  - your question, then the released answer
  - or, if nothing was released, a plain explanation ("Answer withheld" or "No answer released") and the recorded reason. A 200 response can still carry a `failed` or `budget_exhausted` trace.
  - The terminal status and stop code are under **Diagnostic details**, and any withheld draft is under **Withheld draft (not released)**. Both are collapsed, and a withheld draft is never shown as an answer.
- **Three primary metrics:**
  - **Request time (client, end to end):** measured by the dashboard, including network and server time.
  - **Model calls (used / allowed).**
  - **Estimated cost:** from the backend's configured per-token rates, and not a bill. A known zero shows `$0`. If any call's cost is unknown, it reads **Estimate incomplete**, with the known-cost subtotal, and a line below the metrics gives the reason: missing rates, or missing usage when the provider didn't report token counts.
- **Detailed metrics** (collapsed), with every other recorded value:
  - models used
  - input, output and reasoning tokens
  - same-model retries and tier escalations
  - verification calls
- **The route in one sentence**, then the interactive **computational pathway**. Replay it, zoom it, and click a step to inspect it.
- **Evidence and verification** (collapsed): what backs the answer, and whether it was completed locally with no model call.
- **Technical details:**
  - **Confidence check:** the decision, and the heuristic score against its threshold. This is an evidence score, not a probability. The check's reasons are listed below it.
  - **Steps that actually ran, in order:** the tool, or the tier and model; the attempt and status; the step time; and the draft's role (rejected draft (not released), released answer, or call did not produce a draft). The *sum of step times* (`trace.total_latency_ms`) is shown here.
  - **Why this route?**
  - **Token budget: allocated vs used.**

**If something goes wrong:**

| What you see | What to do |
|---|---|
| "Cannot reach the NeuroRoute API" | Start Window 1 with the command above. |
| "No response … within 300 s" | Check the uvicorn window. The backend may still be working, so don't resubmit until it finishes. |
| "The API rejected the request (HTTP 422)" | Edit the question, or check the attachment if one was sent. The message names the field and the problem. |
| "This question needs a model call, and the backend has no Groq API key (HTTP 503)" | Add `GROQ_API_KEY` to `.env` beside `requirements.txt`, then restart uvicorn. Questions the backend completes locally still work without a key. |

**Settings:**
- `NEUROROUTE_API_URL`: point the page at another endpoint. The default is `http://127.0.0.1:8000/ask`.
- `NEUROROUTE_ASK_TIMEOUT_S`: change the client timeout. The default is 300.

Set either one in Window 2 before starting Streamlit.

**Inference profiles (one command).** `scripts/launch.py` starts the API, the dashboard, or both, with a named inference profile. It uses the Python that runs it. The backend still reads `GROQ_API_KEY` from the environment or `.env`; the launcher only reports whether a key is present and never prints it.

```powershell
py scripts/launch.py all                        # standard: existing production behaviour
py scripts/launch.py all --profile optimized    # EXPERIMENTAL efficiency configuration
py scripts/launch.py all --profile reliable     # EXPERIMENTAL: optimized + knowledge-aware checks
py scripts/launch.py all --profile scoped       # EXPERIMENTAL: reliable + answer-scope token allowances
py scripts/launch.py all --profile scoped_checked   # EXPERIMENTAL: scoped + list-aware checks (judge demo)
py scripts/launch.py api --profile reliable     # API only (use your own dashboard window)
py scripts/launch.py all --profile reliable --dry-run   # show the configuration; start nothing
```

| Profile | What it is | `NR_TRUNCATION_RETRY` | `NR_MEDIUM_DRAFTER` | `NR_TOKEN_POLICY` | `NR_FACT_POLICY` | `NR_COMPLETION_POLICY` |
|---|---|---|---|---|---|---|
| `standard` (default) | existing production behaviour | `escalate` | `medium` | `route_cap` | `off` | `model` |
| `optimized` (**experimental**) | efficiency configuration | `same_model_larger_cap` | `price_dominant` | `adaptive_first_call` | `off` | `model` |
| `reliable` (**experimental**) | optimized + knowledge-aware checks + deterministic completion | `same_model_larger_cap` | `price_dominant` | `adaptive_first_call` | `knowledge_checks` | `deterministic` |
| `scoped` (**experimental**) | reliable + [answer-scope token allowances](#experimental-answer-scope-token-allowances-opt-in) | `same_model_larger_cap` | `price_dominant` | `answer_scope` | `knowledge_checks` | `deterministic` |
| `scoped_checked` (**experimental**) | scoped + [scope-aware retries and list verification](#experimental-scoped-checked-scope-aware-retries-and-list-verification) | `same_model_larger_cap` | `price_dominant` | `answer_scope` | `knowledge_checks_scoped` | `deterministic` |

Every profile sets all five variables explicitly, so a policy variable already in your shell (for example a leftover `NR_FACT_POLICY`) never changes what `standard` or `optimized` mean.

**What `reliable` adds, and what it does not.** Everything under "Knowledge-aware adaptive inference" above: trusted element and unit references, one independent cross-check of factual answers no trusted record backs, deterministic zero-call answers when a tool fully answers the question, and the earlier bounded checks. Before this milestone it was optimized + `bounded_checks` only. Direct answers with no tool result or source behind them get the bounded checks described under "Opt-in factual reliability policy": a draft that says it is unsure or gives conflicting answers is withheld; a biography with no reference, or a calculation the calculator could not interpret, gets one cross-check by a different model. **A second model agreeing is secondary evidence, not proof:** it is labelled "model cross-check" and never treated like a tool result or a source. It now withholds a confident wrong fact when a trusted record contradicts it or when an independent answer conflicts with it; it still cannot catch an error both models share, or a fact outside the reference collections when the cross-check agrees. It costs up to one extra call on cross-checked factual answers and zero calls on deterministic ones.

`all` always connects the dashboard to the API it starts, even if your shell has `NEUROROUTE_API_URL` set (the launcher says it is ignoring it); `dashboard` alone keeps an explicitly set `NEUROROUTE_API_URL`, so it can point at an external backend. Both ports are checked first: if either is taken, nothing starts and the running service is left alone. Each process must answer its health check before the next starts; if one exits, the launcher stops the other; Ctrl+C stops both. Only processes the launcher started are ever stopped.

The profile applies only to the processes the launcher starts. Nothing is written to `.env` or your shell. The banner names the active profile and all five values. Every Live Ask result shows, under **Why this route?** → **Active inference policy**, the profile its own trace matches (standard, optimized, reliable or a custom combination) and all five policies the request actually ran with; a trace records `plan.fact_policy` and `plan.completion_policy` only when they are on, so their absence means `off` / `model`.

**Offline tests:** `tests/test_live_ask.py` drives the page with Streamlit's `AppTest` and a recording `httpx.MockTransport`. It makes no network calls. One of its tests forwards the page's request into the real `/ask` endpoint backed by the offline fixture model.

### Policy progression (saved live runs, offline)

**Policy progression** (a section of **Performance** in the navigation bar) compares three adaptive policies, each measured in its own live benchmark run on the same 18 preregistered development questions (one per family), against the always-large arm from that same run. It needs no API key and no FastAPI server, and it makes no model calls. It reads the saved runs through `dashboard/progression_data.py` and never writes to them.

From the repo root:

```powershell
python -m streamlit run dashboard/app.py
```

Then click **Performance** in the navigation bar and choose **Policy progression** (or open `http://localhost:8501/Performance?section=policy`; the old `/Policy_progression` URL still works).

**One scoring basis.** Every saved answer is rescored in memory with the current scorer (`scripts/score_eval.py`), so all three runs are counted the same way. The verdict each run recorded is kept and shown wherever the two differ: the same-model retry run recorded 14/18 and rescores to 15/18 (dev-sequences-1). Calls, cost, token caps, finish reasons and latency are always the saved run's own measurements.

**Checks before anything is compared**, each with a message naming the problem:
- every run is a live development run;
- no run appears in two experiment folders, and each folder's run recorded the policy that folder stands for (escalate + medium, same_model_larger_cap + medium, same_model_larger_cap + price_dominant; a run saved before the medium-drafter setting existed counts as medium);
- all runs cover the same question IDs, with exactly one adaptive and one always-large record per ID;
- all runs recorded the same dataset hash as the local `data/eval/questions.jsonl`;
- missing files, malformed JSON, duplicate records and folders holding more than one run are rejected.

**60-second demo walkthrough:**
1. **First screen (≈15 s).** The policy cards and the table show the progression: escalate on cutoff → same-model retry → retry plus price-based drafter. Adaptive goes from 10 to 15 correct out of 18 with 0 wrong releases, and its cost falls from $0.00783145 to $0.00403518. The trade-off table compares each policy with always-large from the same run. The final policy scores 15 vs 14, costs $0.00403518 vs $0.00417112 (3.3% cheaper), and its median latency is 1,141.3 vs 817.7 ms (slower).
2. **Click "Show dev-sequences-1" (≈15 s): accuracy.** The final adaptive run is cut off at 128 tokens, then a **same-model retry** at 512 releases the correct 383. Always-large releases an unfinished derivation that was cut off at 512 tokens. The first policy escalated small → medium at the same 128-token cap and withheld.
3. **Click "Show dev-budget-1" (≈15 s): cost.** The recorded drafter reason shows why the price-based policy drafted on GPT-OSS-120B instead of Qwen. Both runs with a 512-token retry still withhold this answer, but the row's cost falls from $0.00353840 to $0.00068124.
4. **Click "Show dev-dorm-fees-2" (≈15 s): escalation.** In the final run a completed small-model draft was not accepted, and the next call **escalated small → medium**. Compare the same-model retry in step 2: both show "escalations 1", and the page tells them apart from the saved model IDs.

The records do not contain the text of a rejected intermediate draft, the confidence check's reasons, or per-attempt cost and latency. The page says so and shows cost and latency per question.

**Where the runs come from.** The repo ships byte-for-byte copies of the three runs' `summary.json` and `results.jsonl` in `demo_data/policy_progression/<experiment>/<run id>/`, so a fresh checkout works as is. `.gitattributes` keeps those files and `data/eval/questions.jsonl` byte-exact on checkout, because the page checks the dataset's SHA-256 against each run. The page uses the first of these that applies, and names it in a caption:
1. `NEUROROUTE_EXPERIMENTS_DIR`, if set. If that folder is missing or wrong, the page shows the error and does not fall back.
2. A `neuroroute_eval_logs` folder next to the repo, if it exists. This is the original location of the runs, and it is validated the same way.
3. Otherwise, the packaged copies.

To read the same layout from another folder:

```powershell
$env:NEUROROUTE_EXPERIMENTS_DIR = "D:\demo\neuroroute_eval_logs"; python -m streamlit run dashboard/app.py
```

**Offline tests:** `tests/test_policy_progression.py` covers the loader and drives the page with `AppTest`. It uses synthetic experiment folders for the edge cases: recorded vs rescored verdicts, mismatched cohorts, non-live runs, dataset mismatch, duplicates and incomplete costs. It also opens the page against the packaged runs, checks the displayed figures against their `results.jsonl`, checks that the packaged copies match the originals when the sibling folder is present, and rehearses the fallback order (override, sibling folder, packaged copies).

## Plan

| Day | Piece | File |
|---|---|---|
| 1 | Tier gateway, Groq provider, cost/latency per call | `models/`, `scripts/smoke_tiers.py` |
| 2 | Complexity estimator (difficulty, risk, tools) | `estimator.py` |
| 3 | Router → plan graph, executor → trace, tools | `router.py`, `executor.py`, `tools/` |
| 4 | Confidence check + verifier | `confidence.py` |
| 5 | Automatic escalation and termination | `executor.py` |
| 5 | Benchmark adaptive vs always-large, dashboard | `scripts/benchmark.py`, `dashboard/` |
