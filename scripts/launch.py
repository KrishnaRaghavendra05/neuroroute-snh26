"""Start the NeuroRoute API (POST /ask) and/or the Streamlit dashboard with a named inference profile.

    py scripts/launch.py all                          # standard: production defaults, API + dashboard
    py scripts/launch.py all --profile optimized      # EXPERIMENTAL efficiency configuration
    py scripts/launch.py all --profile reliable       # EXPERIMENTAL optimized + knowledge-aware checks
    py scripts/launch.py api --profile optimized      # API only (Ctrl+C stops what was started)
    py scripts/launch.py dashboard                    # dashboard only (the backend owns the policy)
    py scripts/launch.py api --profile optimized --dry-run   # show what would run; start nothing

Profiles change ONLY the launched processes' environment (a copy of this one); nothing is written to
.env, the registry or your shell, so production defaults stay as they are and reverting is just
relaunching with --profile standard. Every profile sets ALL FIVE policy variables explicitly
(NR_TRUNCATION_RETRY, NR_MEDIUM_DRAFTER, NR_TOKEN_POLICY, NR_FACT_POLICY, NR_COMPLETION_POLICY), so a value
inherited from your shell can never change what a profile means: standard is always the production defaults.

  standard   existing production behaviour (escalate, medium drafter, route cap, fact policy off,
             completion by a model)
  optimized  EXPERIMENTAL efficiency configuration (same-model truncation retry, price-dominant medium
             drafter, adaptive first-call allocation); fact policy off; completion by a model
  reliable   EXPERIMENTAL: optimized + NR_FACT_POLICY=knowledge_checks (knowledge-dependency estimate, trusted
             local references for elements and units, one independent cross-check of factual answers with no
             trusted source, plus the earlier bounded checks) + NR_COMPLETION_POLICY=deterministic (fully
             supported arithmetic, counts, money problems and reference lookups are answered with no model
             call). A second model agreeing is secondary evidence only: it does not establish that an
             answer is true.

"all" always connects the dashboard to the API it starts (an inherited NEUROROUTE_API_URL is
overridden and reported); "dashboard" alone keeps an explicitly configured external backend. Ports are
checked before anything starts (an occupied port is left alone and nothing is started); each child must
become healthy before the next starts; if one owned child exits, the other is stopped; Ctrl+C stops
both. Only processes this launcher started are ever stopped.

The Groq key is never read into this script's output: the backend loads GROQ_API_KEY from the
environment or from .env beside requirements.txt, as before. The launcher only reports whether a key is
present. Uses the Python interpreter that runs it (the existing installed environment).
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_VARS = ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY",
               "NR_COMPLETION_POLICY")
DEFAULTS = {"NR_TRUNCATION_RETRY": "escalate", "NR_MEDIUM_DRAFTER": "medium", "NR_TOKEN_POLICY": "route_cap",
            "NR_FACT_POLICY": "off", "NR_COMPLETION_POLICY": "model"}
_OPTIMIZED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
              "NR_TOKEN_POLICY": "adaptive_first_call", "NR_FACT_POLICY": "off", "NR_COMPLETION_POLICY": "model"}
PROFILES: dict[str, dict[str, str]] = {   # every profile sets every policy variable
    "standard": dict(DEFAULTS),                                   # production defaults
    "optimized": dict(_OPTIMIZED),                                # EXPERIMENTAL efficiency configuration
    # EXPERIMENTAL optimized + knowledge-aware checks + deterministic tool-only completion
    "reliable": {**_OPTIMIZED, "NR_FACT_POLICY": "knowledge_checks", "NR_COMPLETION_POLICY": "deterministic"},
    # EXPERIMENTAL reliable + Auto answer caps sized by the question's answer scope (neuroroute.answer_scope)
    "scoped": {**_OPTIMIZED, "NR_TOKEN_POLICY": "answer_scope", "NR_FACT_POLICY": "knowledge_checks",
               "NR_COMPLETION_POLICY": "deterministic"},
    # EXPERIMENTAL scoped + list-aware independent checks, a check deferred past a cut-off draft and a larger retry
    "scoped_checked": {**_OPTIMIZED, "NR_TOKEN_POLICY": "answer_scope", "NR_FACT_POLICY": "knowledge_checks_scoped",
                       "NR_COMPLETION_POLICY": "deterministic"},
}
LABELS = {"standard": "STANDARD (production defaults)",
          "optimized": "OPTIMIZED - EXPERIMENTAL (efficiency configuration; not the production default)",
          "reliable": "RELIABLE - EXPERIMENTAL (optimized + knowledge-aware checks and deterministic completion; "
                      "not the production default)",
          "scoped": "SCOPED - EXPERIMENTAL (reliable + answer-scope token allowances; starting limits to benchmark, "
                    "not the production default)",
          "scoped_checked": "SCOPED_CHECKED - EXPERIMENTAL (scoped + list-aware independent checks and a larger "
                            "retry for cut-off drafts; offline candidate, not live-tested; not the production default)"}


def child_env(profile: str, base: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of base (default: this process's environment) with exactly the profile's policy variables: all
    four are set, so an inherited NR_* value never leaks into a profile."""
    env = dict(os.environ if base is None else base)
    for k in POLICY_VARS:
        env.pop(k, None)
    env.update(PROFILES[profile])
    return env


def key_status(env: dict[str, str], dotenv_path: Path = ROOT / ".env") -> str:
    """Whether the backend will find a Groq key. Never returns or prints the value."""
    if env.get("GROQ_API_KEY", "").strip():
        return "Groq API key: set in the environment (value not shown)"
    if dotenv_path.is_file():
        for line in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().removeprefix("export ").strip() == "GROQ_API_KEY" and value.strip().strip("'\""):
                return "Groq API key: found in .env (value not shown)"
    return "Groq API key: NOT FOUND - Live Ask will get HTTP 503 until GROQ_API_KEY is in .env or the environment"


def banner(profile: str, env: dict[str, str]) -> list[str]:
    lines = [f"NeuroRoute inference profile: {LABELS[profile]}"]
    for k in POLICY_VARS:
        v = env.get(k)
        note = " (production default)" if v == DEFAULTS[k] else " (EXPERIMENTAL)"
        lines.append(f"  {k} = {v}{note}" if v else f"  {k} unset (default {DEFAULTS[k]})")
    lines.append("  " + key_status(env))
    if profile in ("reliable", "scoped", "scoped_checked"):
        lines.append("  Fact policy: bounded cross-checks of unsupported direct answers. Another model's agreement is "
                     "secondary evidence; it does not establish that an answer is true.")
    if profile in ("scoped", "scoped_checked"):
        lines.append("  Token policy: Auto answer caps sized by the question's answer scope (256 for a single fact up "
                     "to 2,048); starting limits to benchmark, not measured optima.")
    if profile != "standard":
        lines.append("  Revert: stop this process and run the same command with --profile standard.")
    return lines


def commands(target: str, host: str, port: int, dashboard_port: int) -> list[list[str]]:
    py = sys.executable
    api = [py, "-m", "uvicorn", "neuroroute.api:app", "--host", host, "--port", str(port)]
    dash = [py, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", str(dashboard_port)]
    return {"api": [api], "dashboard": [dash], "all": [api, dash]}[target]


def _reach(host: str) -> str:
    """Address a client uses to reach a server bound to host (wildcards are reached via loopback)."""
    return "127.0.0.1" if host in ("", "0.0.0.0", "::", "[::]") else host


def build_env(profile: str, target: str, host: str, port: int,
              base: dict[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Child environment plus notes. "all": the dashboard ALWAYS targets the API this command starts (an
    inherited NEUROROUTE_API_URL is overridden and reported). "dashboard": an explicitly configured
    NEUROROUTE_API_URL (an external backend) is kept; otherwise the local API at host:port."""
    base = dict(os.environ if base is None else base)
    env, notes = child_env(profile, base), []
    if target == "api":
        return env, notes
    own = f"http://{_reach(host)}:{port}/ask"
    inherited = base.get("NEUROROUTE_API_URL", "").strip()
    if target == "all":
        if inherited and inherited != own:
            notes.append(f"Ignoring inherited NEUROROUTE_API_URL={inherited}: 'all' connects the dashboard "
                         f"to the API it starts.")
        env["NEUROROUTE_API_URL"] = own
    else:
        env["NEUROROUTE_API_URL"] = inherited or own
        if inherited:
            notes.append(f"Dashboard targets the configured backend NEUROROUTE_API_URL={inherited}.")
    return env, notes


def port_free(host: str, port: int) -> bool:
    """False if something already listens on (host, port) or the port cannot be bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as c:
        c.settimeout(0.5)
        if c.connect_ex((_reach(host), port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as b:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: refuse to share a port another socket holds
            b.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            b.bind(("0.0.0.0" if _reach(host) == "127.0.0.1" and host != "127.0.0.1" else host, port))
        except OSError:
            return False
    return True


def http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1.0) as r:  # noqa: S310 (local health URL built here)
            return 200 <= r.status < 300
    except (OSError, ValueError):
        return False


def _exit_code(rc: int) -> int:
    """A child's code as this launcher's exit status: 1..255 (Windows codes such as 0xFFFFFFFF become 1)."""
    return rc if 0 < rc < 256 else 1


def stop_owned(owned: list[tuple[str, object]], grace: float = 10.0) -> None:
    """Terminate ONLY the child processes this launcher started (never searches for or kills others)."""
    for _, p in owned:
        if p.poll() is None:
            p.terminate()
    for name, p in owned:
        try:
            p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            print(f"{name} did not stop within {grace:.0f} s; killing it.")
            p.kill()


def main(argv: list[str] | None = None, *, popen=None, probe=None, port_free=None, sleep=None,
         startup_timeout: float = 60.0, max_polls: int | None = None, ready_sleep=None) -> int:
    ap = argparse.ArgumentParser(description="Launch NeuroRoute with a named inference profile.")
    ap.add_argument("target", choices=("api", "dashboard", "all"))
    ap.add_argument("--profile", choices=tuple(PROFILES), default="standard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dashboard-port", type=int, default=8501)
    ap.add_argument("--dry-run", action="store_true", help="print the configuration and commands; start nothing")
    args = ap.parse_args(argv)
    popen = popen or subprocess.Popen
    probe = probe or http_ok
    is_free = port_free or globals()["port_free"]
    sleep = sleep or time.sleep
    ready_sleep = ready_sleep or sleep

    env, notes = build_env(args.profile, args.target, args.host, args.port)
    cmds = commands(args.target, args.host, args.port, args.dashboard_port)
    names = {"api": ["api"], "dashboard": ["dashboard"], "all": ["api", "dashboard"]}[args.target]
    for line in banner(args.profile, env) if args.target != "dashboard" else \
            ["Dashboard only: the active inference profile is whatever the running API was started with "
             "(each Live Ask result shows the policies its trace recorded)."]:
        print(line)
    for line in notes:
        print("  " + line)
    if "dashboard" in names:
        print(f"  dashboard -> {env['NEUROROUTE_API_URL']}")
    for c in cmds:
        print("  run: " + " ".join(Path(c[0]).name if i == 0 else a for i, a in enumerate(c)))
    if args.dry_run:
        print("Dry run: nothing started.")
        return 0

    ports = {"api": args.port, "dashboard": args.dashboard_port}
    busy = [n for n in names if not is_free(args.host if n == "api" else "127.0.0.1", ports[n])]
    for n in busy:
        print(f"Cannot start the {n}: port {ports[n]} is already in use (another service is running there; "
              f"it was left alone). Choose another --{'port' if n == 'api' else 'dashboard-port'}.")
    if busy:
        return 2
    health = {"api": f"http://{_reach(args.host)}:{args.port}/health",
              "dashboard": f"http://127.0.0.1:{args.dashboard_port}/_stcore/health"}
    label = {"api": "API", "dashboard": "dashboard"}
    owned: list[tuple[str, object]] = []
    try:
        for name, cmd in zip(names, cmds):
            p = popen(cmd, cwd=ROOT, env=env)
            owned.append((name, p))
            deadline = time.monotonic() + startup_timeout
            while True:
                rc = p.poll()
                if rc is not None:
                    print(f"{label[name]} exited during startup (code {rc}); stopping what this launcher started.")
                    stop_owned(owned)
                    return _exit_code(rc)
                if probe(health[name]):
                    print(f"{label[name]} ready: {health[name].rsplit('/', 1)[0]}")
                    break
                if time.monotonic() >= deadline:
                    print(f"{label[name]} did not become ready within {startup_timeout:.0f} s; "
                          f"stopping what this launcher started.")
                    stop_owned(owned)
                    return 4
                ready_sleep(0.5)
        polls = 0
        while max_polls is None or polls < max_polls:  # supervise: one child ending stops the other
            polls += 1
            for name, p in owned:
                rc = p.poll()
                if rc is not None:
                    others = [o for o in owned if o[1] is not p]
                    print(f"{label[name]} exited unexpectedly (code {rc}); stopping "
                          f"{', '.join(label[o[0]] for o in others) or 'nothing else'}.")
                    stop_owned(others)
                    return _exit_code(rc)
            sleep(0.5)
        stop_owned(owned)  # only reached in tests (bounded supervision)
        return 0
    except KeyboardInterrupt:
        stop_owned(owned)
        return 130


if __name__ == "__main__":
    sys.exit(main())
