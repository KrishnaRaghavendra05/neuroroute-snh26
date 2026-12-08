"""Offline "Explore a route" demo: run one question through the POST /ask
logic with the real local retriever and calculator and a scripted model.

    from demo import EXAMPLES, run_demo
    trace = run_demo(EXAMPLES[2].question)

No API key, no FastAPI server, no evaluation answer keys. Model replies,
token counts and costs come from neuroroute.fixtures.OfflineFixtureProvider
(FIXTURE data); estimation, routing, retrieval, the calculator, the confidence
check, escalation and the budget are the production code.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Streamlit only puts the page's own folder on sys.path; make the repo's
# neuroroute package importable whatever directory the app was launched from.
_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path[:1] != [_ROOT]:  # first, so a same-named folder elsewhere cannot shadow the package
    sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]

from neuroroute.api import TOOLS, get_retriever  # noqa: E402
from neuroroute.config import Settings  # noqa: E402
from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.fixtures import OfflineFixtureProvider  # noqa: E402
from neuroroute.models.gateway import Gateway  # noqa: E402
from neuroroute.planning import Policies, plan_request, policies_from_env  # noqa: E402
from neuroroute.schemas import Trace  # noqa: E402


@dataclass(frozen=True)
class Example:
    key: str
    label: str
    question: str
    canned: str | None = None  # scripted small-model reply (FIXTURE); None = generic fixture rule


EXAMPLES = (
    Example("simple", "Simple fact: one small-model call",
            "Who painted the Mona Lisa?",
            canned="Leonardo da Vinci painted the Mona Lisa."),
    Example("campus", "Campus handbook: retrieval and calculator",
            "According to the campus handbook, what is the total standard double-room dorm fee for three semesters?",
            canned="The total standard double-room fee for three semesters is $4,350 "
                   "(3 x $1,450 per semester) [housing.md#dorm-fees]."),
    # No canned reply: the fixture's small tier slips by one on calculator results.
    Example("escalation", "Arithmetic: rejected draft, then escalation",
            "What is 2359 * 47?"),
)
CANNED = {e.question: e.canned for e in EXAMPLES if e.canned}
SETTINGS = Settings(groq_api_key="offline-fixture")


def make_provider() -> OfflineFixtureProvider:
    """The scripted model provider (FIXTURE). Separate function so tests can count calls."""
    return OfflineFixtureProvider(SETTINGS, canned=CANNED)


def run_demo(query: str, policies: Policies | None = None) -> Trace:
    """Same steps as POST /ask: estimate -> plan (neuroroute.planning, the same NR_* policy settings
    as POST /ask unless policies is given; all unset = production defaults) -> execute, offline."""
    gw = Gateway(make_provider(), SETTINGS)
    est = estimate(query)
    plan = plan_request(est, "auto", gw.spec, policies or policies_from_env())
    return execute(gw, query, plan, retriever=get_retriever(), tools=TOOLS, estimate=est)
