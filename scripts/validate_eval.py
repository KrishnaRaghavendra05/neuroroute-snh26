"""Validate the NeuroRoute evaluation dataset (data/eval/questions.jsonl).

    py scripts/validate_eval.py                 # from the repo root; exit 0 = valid
    py scripts/validate_eval.py --data other.jsonl --no-composition

Two kinds of checks:
  * Structure: row count and composition, unique IDs, required/allowed fields,
    answer shapes, split membership, duplicate questions, template families and
    source sections that cross the split, seed templates leaking into held-out,
    and source references that resolve to a corpus section.
  * Answer keys: every key is recomputed from its row's `check` recipe with the
    standard library only (exact Fraction arithmetic, datetime/calendar, and
    brute-force search for constraint problems). Corpus keys are checked
    against the cited section text, parsed here independently.
    `manual` checks (general knowledge) are listed for human review.

Independence: this file never imports neuroroute. NeuroRoute's calculator,
retriever ranking, model replies and confidence checker are never the oracle.
"""
from __future__ import annotations

import argparse
import ast
import calendar
import datetime
import itertools
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "eval" / "questions.jsonl"
CORPUS = ROOT / "data" / "corpus"
SEEDS = ROOT / "data" / "questions.jsonl"
EXAMPLES = ROOT / "data" / "eval" / "scoring_examples.jsonl"  # acceptance cases for the future scorer

SPLITS = {"dev": "dev-", "heldout": "ho-"}
DIFFICULTIES = ("easy", "medium", "hard")
TASKS = ("direct", "arithmetic", "multi_step", "constraint", "corpus_lookup", "corpus_calc")
CAPABILITIES = {"calculator", "retrieval"}
ANSWER_TYPES = ("number", "text")
REQUIRED = ("id", "split", "question", "difficulty", "task", "family", "capabilities",
            "answer_type", "answer", "sources", "check")
OPTIONAL = ("unit", "tolerance", "aliases", "confusers", "notes")
CHECK_KINDS = ("expr", "search", "source", "manual")
# The frozen composition of the scored set.
EXPECTED = {"total": 100, "split": {"dev": 60, "heldout": 40},
            "difficulty": {"easy": 34, "medium": 33, "hard": 33}}

# Unit vocabulary for number answers (the scoring contract, see README).
# Measurement units: the scorer accepts a unitless reply (it inherits the unit
# the question asks for) or one of the listed spellings; any OTHER measurement
# unit fails, even a convertible one (no conversion: "4.5 m" is wrong for cm).
# Count nouns ("people", "books") label what is counted; they never conflict.
MEASUREMENT_UNITS = {
    "USD": ("$", "usd", "dollar", "dollars"),
    "USD per kg": ("$/kg", "$ per kg", "dollars per kg", "dollars per kilogram", "usd/kg", "per kg"),
    "percent": ("%", "percent", "per cent"),
    "hours": ("h", "hr", "hrs", "hour", "hours"),
    "minutes": ("min", "mins", "minute", "minutes"),
    "seconds": ("s", "sec", "secs", "second", "seconds"),
    "days": ("day", "days"),
    "business days": ("business day", "business days", "working days"),
    "years": ("year", "years", "yr", "yrs", "years old"),
    "cm": ("cm", "centimeter", "centimeters", "centimetre", "centimetres"),
    "liters": ("l", "liter", "liters", "litre", "litres"),
    "g": ("g", "gram", "grams"),
    "km/h": ("km/h", "kmh", "kph", "km per hour", "kilometers per hour", "kilometres per hour"),
    "square meters": ("m2", "m²", "sq m", "square meter", "square meters", "square metre", "square metres"),
    "degrees Celsius": ("°c", "c", "degrees", "degrees celsius", "degree celsius", "celsius"),
}
COUNT_NOUNS = {"eggs", "units", "people", "children", "items", "semesters", "books", "renewals",
               "sides", "coins", "day of semester"}

RE_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
RE_SOURCE = re.compile(r"^[\w\-]+\.md#[\w\-]+$")
MAX_TEXT_WORDS = 8
SEARCH_LIMIT = 2_000_000  # combinations per search


# ---- normalization (also the documented scoring normalization) -------------------------------

def normalize(text: str) -> str:
    """casefold, strip accents, punctuation -> space, collapse whitespace."""
    t = unicodedata.normalize("NFKD", text.casefold())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s]|_", " ", t)
    return " ".join(t.split())


def skeleton(question: str) -> str:
    """Template fingerprint: normalized text with every number replaced by #."""
    return re.sub(r"\d+", "#", normalize(question.replace(",", "")))


# ---- corpus (independent of neuroroute.tools.retrieval) ----------------------------------------

def load_corpus(corpus_dir: Path) -> dict[str, str]:
    """{"file.md#slug": section text} for every '##' (or deeper) heading."""
    sections: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.md")):
        current, body = None, []
        for line in path.read_text(encoding="utf-8").splitlines() + ["## <end>"]:
            m = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
            if m:
                if current:
                    sections[current] = " ".join(" ".join(body).split())
                heading = m.group(2)
                current = (f"{path.name}#{re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')}"
                           if len(m.group(1)) >= 2 and heading != "<end>" else None)
                body = []
            else:
                body.append(line)
    return sections


WORD_NUMBERS = {"once": 1, "twice": 2, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def numbers_in(text: str) -> set[Fraction]:
    found = {Fraction(Decimal(n)) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}
    found |= {Fraction(v) for w, v in WORD_NUMBERS.items() if re.search(rf"\b{w}\b", text.lower())}
    return found


# ---- safe expression evaluation (exact arithmetic) ---------------------------------------------

def _sqrt(x) -> Fraction:
    """Square root to 40 significant digits (far beyond any tolerance used)."""
    x = Fraction(x)
    with localcontext() as ctx:
        ctx.prec = 40
        return Fraction((Decimal(x.numerator) / Decimal(x.denominator)).sqrt())


def _argmin(*pairs):
    """argmin('A', cost_a, 'B', cost_b, ...) -> the unique cheapest name."""
    names, costs = pairs[0::2], pairs[1::2]
    best = min(costs)
    winners = [n for n, c in zip(names, costs) if c == best]
    if len(winners) != 1:
        raise ValueError(f"tie for the minimum: {winners}")
    return winners[0]


def _minutes_between(start: str, end: str) -> int:
    """Minutes from HH:MM to HH:MM (24 h clock); an earlier end means the next day."""
    t0, t1 = (datetime.datetime.strptime(t, "%H:%M") for t in (start, end))
    if t1 < t0:
        t1 += datetime.timedelta(days=1)
    return int((t1 - t0).total_seconds() // 60)


HELPERS = {
    "abs": abs, "min": min, "max": max,
    "ceil": lambda x: math.ceil(x), "floor": lambda x: math.floor(x), "sqrt": _sqrt,
    "digits": lambda n: tuple(int(d) for d in str(int(n))),
    "argmin": _argmin,
    "month_days": lambda y, m: calendar.monthrange(int(y), int(m))[1],
    "year_days": lambda y: 366 if calendar.isleap(int(y)) else 365,
    "weekday": lambda y, m, d: calendar.day_name[datetime.date(int(y), int(m), int(d)).weekday()],
    "minutes_between": _minutes_between,
}
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
            ast.Name, ast.Load, ast.Constant, ast.Tuple, ast.List,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
            ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


class _Exact(ast.NodeTransformer):
    """Turn every numeric literal into an exact Fraction (3.25 -> Fraction('3.25'))."""

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ast.copy_location(
                ast.Call(ast.Name("_F", ast.Load()), [ast.Constant(repr(node.value))], []), node)
        return node


def compile_expr(source: str):
    tree = ast.parse(source, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"disallowed syntax {type(node).__name__} in {source!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in HELPERS
                                               or isinstance(node.func, ast.Name) and node.func.id == "who"):
            raise ValueError(f"only helper calls are allowed in {source!r}")
    tree = ast.fix_missing_locations(_Exact().visit(tree))
    return compile(tree, "<check>", "eval")


def evaluate(code, env: dict):
    return eval(code, {"__builtins__": {}, "_F": Fraction, **HELPERS}, env)  # AST is whitelisted


# ---- search -----------------------------------------------------------------------------------

def run_search(spec: dict, base: dict | None = None):
    """Brute force. Domains: vars {name: [lo, hi]} (inclusive integers), perm [names]
    (positions 1..n, all different), or assign {names, values} (a bijection).
    Modes: unique (every solution gives the same result), min, max, count, sum."""
    base = dict(base or {})
    where = [compile_expr(w) for w in spec.get("where", [])]
    result = compile_expr(spec["result"])
    if "vars" in spec:
        names = list(spec["vars"])
        ranges = [range(lo, hi + 1) for lo, hi in spec["vars"].values()]
        size = math.prod(len(r) for r in ranges)
        assignments = (dict(zip(names, (Fraction(v) for v in combo))) for combo in itertools.product(*ranges))
    elif "perm" in spec:
        names = spec["perm"]
        size = math.factorial(len(names))
        assignments = (dict(zip(names, combo)) for combo in itertools.permutations(range(1, len(names) + 1)))
    elif "assign" in spec:
        names, values = spec["assign"]["names"], spec["assign"]["values"]
        if len(names) != len(values):
            raise ValueError("assign needs as many values as names")
        size = math.factorial(len(names))
        assignments = (dict(zip(names, combo)) for combo in itertools.permutations(values))
    else:
        raise ValueError("search needs vars, perm or assign")
    if size > SEARCH_LIMIT:
        raise ValueError(f"search space {size} exceeds {SEARCH_LIMIT}")

    results = []
    for a in assignments:
        env = {**base, **a, "who": (lambda target, a=a: next(k for k, v in a.items() if v == target))}
        if all(evaluate(w, env) for w in where):
            results.append(evaluate(result, env))
    mode = spec.get("mode", "unique")
    if mode == "count":
        return len(results)
    if not results:
        raise ValueError("search found no solution")
    if mode == "unique":
        if len(set(results)) != 1:
            raise ValueError(f"search found {len(set(results))} different answers: {sorted(set(map(str, results)))[:5]}")
        return results[0]
    if mode == "min":
        return min(results)
    if mode == "max":
        return max(results)
    if mode == "sum":
        return sum(results)
    raise ValueError(f"unknown search mode {mode!r}")


# ---- answer keys ------------------------------------------------------------------------------

def _as_number(value) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError(f"check produced {value!r}, not a number")
    return Fraction(value)


def key_matches(row: dict, computed) -> bool:
    if row["answer_type"] == "number":
        gold, got = Fraction(Decimal(row["answer"])), _as_number(computed)
        tol = Fraction(Decimal(row.get("tolerance", "0")))
        return abs(got - gold) <= tol
    return isinstance(computed, str) and normalize(computed) == normalize(row["answer"])


def check_key(row: dict, corpus: dict[str, str]) -> tuple[str, str | None]:
    """(kind, error or None). Recomputes the key from the row's check recipe."""
    chk = row["check"]
    kind = chk.get("kind")
    if kind == "manual":
        return kind, None if str(chk.get("note", "")).strip() else "manual check needs a note"
    try:
        env: dict = {}
        if kind == "source":
            texts = [corpus[s] for s in row["sources"] if s in corpus]
            quote = " ".join(str(chk.get("quote", "")).split())
            if not quote or not any(quote in t for t in texts):
                return kind, "quote not found in the cited source section"
            in_quote = numbers_in(quote)
            for name, value in chk.get("facts", {}).items():
                if Fraction(Decimal(str(value))) not in in_quote:
                    return kind, f"fact {name}={value} does not appear in the quote"
                env[name] = Fraction(Decimal(str(value)))
            if "expr" not in chk and "search" not in chk:  # direct lookup: the key is in the quote
                if row["answer_type"] == "number":
                    ok = Fraction(Decimal(row["answer"])) in in_quote
                else:
                    q = f" {normalize(quote)} "
                    ok = any(f" {normalize(a)} " in q for a in [row["answer"], *row.get("aliases", [])])
                return kind, None if ok else "answer does not appear in the quote"
        elif kind not in ("expr", "search"):
            return str(kind), f"unknown check kind {kind!r}"
        if "search" in chk or kind == "search":
            computed = run_search(chk["search"] if kind == "source" else chk, env)
        else:
            computed = evaluate(compile_expr(chk["expr"]), env)
        if not key_matches(row, computed):
            shown = float(computed) if isinstance(computed, Fraction) else computed
            return kind, f"answer key {row['answer']!r} != recomputed {shown!r}"
        return kind, None
    except Exception as e:  # a broken recipe is a validation error, not a crash
        return str(kind), f"check failed: {type(e).__name__}: {e}"


# ---- structure --------------------------------------------------------------------------------

def check_row(row: dict, corpus: dict[str, str]) -> list[str]:
    errs = []
    missing = [f for f in REQUIRED if f not in row]
    if missing:
        return [f"missing field(s) {', '.join(missing)}"]
    extra = sorted(set(row) - set(REQUIRED) - set(OPTIONAL))
    if extra:
        errs.append(f"unknown field(s) {', '.join(extra)}")
    if row["split"] not in SPLITS:
        errs.append(f"split {row['split']!r} is not one of {list(SPLITS)}")
    elif not str(row["id"]).startswith(SPLITS[row["split"]]):
        errs.append(f"id must start with {SPLITS[row['split']]!r} for split {row['split']}")
    if row["difficulty"] not in DIFFICULTIES:
        errs.append(f"difficulty {row['difficulty']!r} is not one of {DIFFICULTIES}")
    if row["task"] not in TASKS:
        errs.append(f"task {row['task']!r} is not one of {TASKS}")
    if not isinstance(row["question"], str) or not row["question"].strip():
        errs.append("question must be a non-empty string")
    if not isinstance(row["family"], str) or not row["family"].strip():
        errs.append("family must be a non-empty string")
    caps = row["capabilities"]
    if not isinstance(caps, list) or not set(caps) <= CAPABILITIES:
        errs.append(f"capabilities must be a list drawn from {sorted(CAPABILITIES)}")

    # answer shape
    ans, atype = row["answer"], row["answer_type"]
    if atype == "number":
        if not isinstance(ans, str) or not RE_NUMBER.match(ans):
            errs.append(f"number answer must be a plain decimal string like '4350' or '17.20', got {ans!r}")
        if "unit" in row and row["unit"] not in MEASUREMENT_UNITS and row["unit"] not in COUNT_NOUNS:
            errs.append(f"unit {row['unit']!r} is not in the scoring unit vocabulary")
        if "tolerance" in row:
            tol = row["tolerance"]
            if not isinstance(tol, str) or not RE_NUMBER.match(tol) or Decimal(tol) <= 0:
                errs.append("tolerance must be a positive decimal string")
        for f in ("aliases", "confusers"):
            if f in row:
                errs.append(f"{f} is only for text answers")
    elif atype == "text":
        if not isinstance(ans, str) or not normalize(ans) or len(ans.split()) > MAX_TEXT_WORDS:
            errs.append(f"text answer must be a short phrase (1-{MAX_TEXT_WORDS} words)")
        if "tolerance" in row or "unit" in row:
            errs.append("tolerance/unit are only for number answers")
        confusers = row.get("confusers")
        if not isinstance(confusers, list) or not confusers:
            errs.append("text answers need a non-empty confusers list")
        else:
            golds = {normalize(a) for a in [ans, *row.get("aliases", [])] if isinstance(a, str)}
            if golds & {normalize(c) for c in confusers}:
                errs.append("a confuser equals the answer or an alias")
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or len({normalize(a) for a in aliases} | {normalize(str(ans))}) != len(aliases) + 1:
            errs.append("aliases must be distinct from each other and from the answer after normalization")
    else:
        errs.append(f"answer_type {atype!r} is not one of {ANSWER_TYPES}")

    # sources
    srcs = row["sources"]
    if not isinstance(srcs, list):
        errs.append("sources must be a list")
    else:
        for s in srcs:
            if not isinstance(s, str) or not RE_SOURCE.match(s):
                errs.append(f"source {s!r} is not in file.md#section form")
            elif s not in corpus:
                errs.append(f"source {s!r} does not resolve to a corpus section")
        corpus_task = row["task"] in ("corpus_lookup", "corpus_calc")
        if corpus_task and not srcs:
            errs.append(f"{row['task']} rows need at least one source")
        if corpus_task and "retrieval" not in caps:
            errs.append(f"{row['task']} rows need the retrieval capability")
        if not corpus_task and srcs:
            errs.append("only corpus_lookup/corpus_calc rows cite sources")
    if not isinstance(row["check"], dict) or row["check"].get("kind") not in CHECK_KINDS:
        errs.append(f"check.kind must be one of {CHECK_KINDS}")
    elif row["check"]["kind"] == "source" and row["task"] not in ("corpus_lookup", "corpus_calc"):
        errs.append("source checks are for corpus rows")
    elif row["task"] in ("corpus_lookup", "corpus_calc") and row["check"]["kind"] != "source":
        errs.append("corpus rows must be checked against their source")
    return errs


class InvalidJSON:
    """A nonblank line that is not valid JSON; still a record, so it is reported."""

    def __init__(self, message: str):
        self.message = message


def validate(rows: list, corpus: dict[str, str], seeds: list[dict] | None = None,
             expected: dict | None = EXPECTED, lines: list[int] | None = None) -> dict:
    """Validate every record. `rows` holds one decoded value per nonblank line
    (an InvalidJSON marker for undecodable lines); `lines` gives their line
    numbers (default 1..n). Nothing is filtered out before validation: a
    non-object record is an error and still counts toward the row total.
    Returns {"errors": [...], "checks": Counter, "manual": [ids]}."""
    errors: list[str] = []
    checks: Counter = Counter()
    manual: list[str] = []
    lines = lines or list(range(1, len(rows) + 1))

    ids = Counter(r.get("id") for r in rows if isinstance(r, dict))
    errors += [f"duplicate id {i!r} ({n} rows)" for i, n in ids.items() if n > 1]

    good = []
    for line, r in zip(lines, rows):
        if isinstance(r, InvalidJSON):
            errors.append(f"line {line}: invalid JSON ({r.message})")
            continue
        if not isinstance(r, dict):
            errors.append(f"line {line}: expected a JSON object, got {json.dumps(r)[:40]}")
            continue
        errs = check_row(r, corpus)
        errors += [f"line {line} ({r.get('id', 'no id')}): {e}" for e in errs]
        if not errs:
            good.append(r)

    # duplicates and leakage
    by_norm: dict[str, str] = {}
    for r in good:
        n = normalize(r["question"])
        if n in by_norm:
            errors.append(f"{r['id']}: duplicate question of {by_norm[n]}")
        by_norm.setdefault(n, r["id"])
    for label, key in (("family", lambda r: [r["family"]]),
                       ("template", lambda r: [skeleton(r["question"])]),
                       ("source section", lambda r: r["sources"])):
        splits: dict[str, set] = {}
        for r in good:
            for k in key(r):
                splits.setdefault(k, set()).add(r["split"])
        errors += [f"{label} {k!r} appears in both splits" for k, s in splits.items() if len(s) > 1]
    for seed in seeds or []:
        sk = skeleton(seed.get("question", ""))
        for r in good:
            if r["split"] == "heldout" and skeleton(r["question"]) == sk:
                errors.append(f"{r['id']}: held-out question reuses the template of development seed {seed.get('id')}")
            if normalize(r["question"]) == normalize(seed.get("question", "")):
                errors.append(f"{r['id']}: copies seed {seed.get('id')} (seeds are development history)")

    # answer keys
    for r in good:
        kind, err = check_key(r, corpus)
        checks[kind] += 1
        if kind == "manual" and not err:
            manual.append(r["id"])
        if err:
            errors.append(f"{r['id']}: {err}")

    # composition
    if expected:
        if len(rows) != expected["total"]:
            errors.append(f"expected {expected['total']} rows, found {len(rows)}")
        for field in ("split", "difficulty"):
            got = Counter(r.get(field) for r in good)
            for k, n in expected[field].items():
                if got.get(k, 0) != n:
                    errors.append(f"expected {n} rows with {field}={k}, found {got.get(k, 0)}")
        for split in SPLITS:
            levels = {r["difficulty"] for r in good if r["split"] == split}
            if levels != set(DIFFICULTIES):
                errors.append(f"split {split} lacks difficulty level(s) {sorted(set(DIFFICULTIES) - levels)}")
    return {"errors": errors, "checks": checks, "manual": manual}


def check_examples(records: list[tuple[int, object]], rows: list) -> list[str]:
    """Scorer acceptance examples: {"row", "reply", "expected": correct|incorrect, "why"}.
    Each must reference a development row (held-out keys stay out of examples)."""
    by_id = {r["id"]: r for r in rows if isinstance(r, dict) and "id" in r}
    errs = []
    for line, ex in records:
        where = f"scoring example line {line}"
        if isinstance(ex, InvalidJSON):
            errs.append(f"{where}: invalid JSON ({ex.message})")
        elif not isinstance(ex, dict) or set(ex) != {"row", "reply", "expected", "why"}:
            errs.append(f"{where}: expected an object with exactly row, reply, expected, why")
        elif ex["row"] not in by_id:
            errs.append(f"{where}: unknown row {ex['row']!r}")
        elif by_id[ex["row"]].get("split") != "dev":
            errs.append(f"{where}: examples may only use development rows")
        elif ex["expected"] not in ("correct", "incorrect") or not str(ex["reply"]).strip():
            errs.append(f"{where}: expected must be correct/incorrect and reply non-empty")
    return errs


# ---- CLI --------------------------------------------------------------------------------------

def load_records(path: Path) -> list[tuple[int, object]]:
    """(line number, decoded value) for every nonblank line; undecodable lines
    become InvalidJSON markers. Nothing is dropped."""
    records = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                records.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                records.append((i, InvalidJSON(f"{e.msg} at column {e.colno}")))
    return records


def load_jsonl(path: Path) -> list:
    """Decoded values of every nonblank line (see load_records)."""
    return [value for _, value in load_records(path)]


def report(rows: list[dict]) -> str:
    rows = [r for r in rows if isinstance(r, dict)]
    out = []
    table = Counter((r.get("split"), r.get("difficulty")) for r in rows)
    out.append(f"{'split':10}" + "".join(f"{d:>8}" for d in DIFFICULTIES) + f"{'total':>8}")
    for s in SPLITS:
        out.append(f"{s:10}" + "".join(f"{table[s, d]:>8}" for d in DIFFICULTIES)
                   + f"{sum(table[s, d] for d in DIFFICULTIES):>8}")
    out.append(f"{'all':10}" + "".join(f"{sum(table[s, d] for s in SPLITS):>8}" for d in DIFFICULTIES)
               + f"{len(rows):>8}")
    out.append("")
    tasks = Counter((r.get("task"), r.get("split")) for r in rows)
    out.append(f"{'task':15}{'dev':>6}{'heldout':>9}")
    for t in TASKS:
        out.append(f"{t:15}{tasks[t, 'dev']:>6}{tasks[t, 'heldout']:>9}")
    out.append("")
    fams = Counter((r.get("split"), r.get("family")) for r in rows)
    for s in SPLITS:
        out.append(f"{s} families: " + ", ".join(f"{f} {n}" for (sp, f), n in sorted(fams.items()) if sp == s))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--seeds", type=Path, default=SEEDS)
    ap.add_argument("--examples", type=Path, default=EXAMPLES, help="scorer acceptance examples")
    ap.add_argument("--no-composition", action="store_true", help="skip the frozen 100-row composition check")
    args = ap.parse_args(argv)

    records = load_records(args.data)
    rows = [value for _, value in records]
    seeds = [s for s in load_jsonl(args.seeds) if isinstance(s, dict)] if args.seeds.exists() else []
    result = validate(rows, load_corpus(args.corpus), seeds,
                      None if args.no_composition else EXPECTED, lines=[n for n, _ in records])
    errors = result["errors"]
    if args.examples.exists():
        errors += check_examples(load_records(args.examples), rows)
    print(f"{args.data}: {len(rows)} records")
    print(report(rows))
    print()
    print("answer-key checks: " + ", ".join(f"{k} {n}" for k, n in sorted(result["checks"].items())))
    print(f"manually reviewed (general knowledge): {len(result['manual'])}: {', '.join(result['manual'])}")
    if errors:
        print(f"\nINVALID: {len(errors)} error(s)")
        for e in errors:
            print("  -", e)
        return 1
    print("\nVALID")
    return 0


if __name__ == "__main__":
    sys.exit(main())
