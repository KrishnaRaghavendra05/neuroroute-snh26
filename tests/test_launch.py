"""scripts/launch.py: profiles apply only to the launched process, never print the key, and name the
active configuration. Offline: nothing is started (dry runs and pure helpers only)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("launch", ROOT / "scripts" / "launch.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)
SECRET = "gsk_offline-test-secret-value-1234567890"


OPTIMIZED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
             "NR_TOKEN_POLICY": "adaptive_first_call", "NR_FACT_POLICY": "off", "NR_COMPLETION_POLICY": "model"}
EXPECTED = {
    "standard": {"NR_TRUNCATION_RETRY": "escalate", "NR_MEDIUM_DRAFTER": "medium", "NR_TOKEN_POLICY": "route_cap",
                 "NR_FACT_POLICY": "off", "NR_COMPLETION_POLICY": "model"},
    "optimized": OPTIMIZED,
    "reliable": {**OPTIMIZED, "NR_FACT_POLICY": "knowledge_checks", "NR_COMPLETION_POLICY": "deterministic"},
    "scoped": {**OPTIMIZED, "NR_TOKEN_POLICY": "answer_scope", "NR_FACT_POLICY": "knowledge_checks",
               "NR_COMPLETION_POLICY": "deterministic"},
}
INHERITED = {"NR_TRUNCATION_RETRY": "same_model_larger_cap", "NR_MEDIUM_DRAFTER": "price_dominant",
             "NR_TOKEN_POLICY": "adaptive_first_call", "NR_FACT_POLICY": "bounded_checks",
             "NR_COMPLETION_POLICY": "deterministic"}


def test_policy_variables_are_the_five_backend_settings():
    assert launch.POLICY_VARS == ("NR_TRUNCATION_RETRY", "NR_MEDIUM_DRAFTER", "NR_TOKEN_POLICY", "NR_FACT_POLICY",
                                  "NR_COMPLETION_POLICY")
    assert set(launch.PROFILES) == {"standard", "optimized", "reliable", "scoped", "scoped_checked"}


@pytest.mark.parametrize("profile", ["standard", "optimized", "reliable", "scoped"])
def test_every_profile_sets_all_five_policy_variables(profile):
    env = launch.child_env(profile, {"PATH": "x"})
    assert {k: env[k] for k in launch.POLICY_VARS} == EXPECTED[profile]
    assert env["PATH"] == "x"


@pytest.mark.parametrize("profile", ["standard", "optimized", "reliable", "scoped"])
def test_inherited_policy_variables_never_change_a_profile(profile):
    """An NR_FACT_POLICY (or any NR_* policy) left in the shell must not silently change standard or optimized."""
    for inherited in (INHERITED, {k: "" for k in INHERITED}, EXPECTED["standard"]):
        env = launch.child_env(profile, {**inherited, "A": "1"})
        assert {k: env[k] for k in launch.POLICY_VARS} == EXPECTED[profile] and env["A"] == "1"


def test_reliable_is_optimized_plus_the_fact_and_completion_policies_only():
    diff = {k for k in launch.POLICY_VARS if launch.PROFILES["reliable"][k] != launch.PROFILES["optimized"][k]}
    assert diff == {"NR_FACT_POLICY", "NR_COMPLETION_POLICY"}
    assert launch.PROFILES["reliable"]["NR_FACT_POLICY"] == "knowledge_checks"
    assert launch.PROFILES["reliable"]["NR_COMPLETION_POLICY"] == "deterministic"


def test_profiles_never_touch_this_process_environment(monkeypatch):
    monkeypatch.delenv("NR_TOKEN_POLICY", raising=False)
    launch.child_env("optimized")
    assert "NR_TOKEN_POLICY" not in os.environ


def test_profile_values_are_accepted_by_the_backend():
    from typing import get_args

    from neuroroute.schemas import CompletionPolicy, FactPolicy, MediumDrafter, TokenPolicy, TruncationRetry
    allowed = {"NR_TRUNCATION_RETRY": get_args(TruncationRetry), "NR_MEDIUM_DRAFTER": get_args(MediumDrafter),
               "NR_TOKEN_POLICY": get_args(TokenPolicy), "NR_FACT_POLICY": get_args(FactPolicy),
               "NR_COMPLETION_POLICY": get_args(CompletionPolicy)}
    for profile in launch.PROFILES.values():
        for k, v in profile.items():
            assert v in allowed[k]
    from neuroroute.planning import DEFAULT_COMPLETION_POLICY, DEFAULT_FACT_POLICY
    assert launch.DEFAULTS["NR_FACT_POLICY"] == DEFAULT_FACT_POLICY
    assert launch.DEFAULTS["NR_COMPLETION_POLICY"] == DEFAULT_COMPLETION_POLICY
    from neuroroute.router import DEFAULT_TOKEN_POLICY, DEFAULT_TRUNCATION_RETRY
    assert launch.DEFAULTS["NR_TOKEN_POLICY"] == DEFAULT_TOKEN_POLICY
    assert launch.DEFAULTS["NR_TRUNCATION_RETRY"] == DEFAULT_TRUNCATION_RETRY


@pytest.mark.parametrize("profile", ["optimized", "standard", "reliable", "scoped"])
def test_dry_run_names_the_configuration_and_never_prints_the_key(profile, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    assert launch.main(["all", "--profile", profile, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert SECRET not in out and "value not shown" in out
    assert ("EXPERIMENTAL" in out) == (profile != "standard")
    for k, v in EXPECTED[profile].items():
        assert f"{k} = {v}" in out
    assert ("secondary evidence" in out) == (profile in ("reliable", "scoped"))
    assert ("answer scope" in out) == (profile == "scoped")
    assert "uvicorn neuroroute.api:app --host 127.0.0.1 --port 8000" in out
    assert "streamlit run dashboard/app.py" in out and "Dry run: nothing started." in out


def test_key_status_reads_dotenv_without_returning_the_value(tmp_path):
    f = tmp_path / ".env"
    f.write_text(f'GROQ_API_KEY="{SECRET}"\n', encoding="utf-8")
    s = launch.key_status({}, f)
    assert SECRET not in s and "found in .env" in s
    assert "NOT FOUND" in launch.key_status({}, tmp_path / "missing.env")


def test_launcher_uses_this_python_and_never_reads_the_key_into_a_command():
    for c in launch.commands("all", "127.0.0.1", 8000, 8501):
        assert c[0] == sys.executable and not any("GROQ" in a for a in c)


# ---- regression: "all" must connect the dashboard to the API it starts; supervision of owned children ----

import socket  # noqa: E402


class FakeProc:
    """A stand-in child process (nothing is started). exit_after: polls before it exits on its own."""
    def __init__(self, cmd, exit_after=None, code=1):
        self.cmd, self.exit_after, self.code, self.polls = cmd, exit_after, code, 0
        self.returncode, self.terminated, self.killed = None, False, False

    def poll(self):
        self.polls += 1
        if self.returncode is None and self.exit_after is not None and self.polls > self.exit_after:
            self.returncode = self.code
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0 if self.returncode is None else self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class Harness:
    """Injected popen / readiness probe / port check / sleep; records what the launcher did."""
    def __init__(self, ready=("api", "dashboard"), behaviour=None, busy=()):
        self.ready, self.behaviour, self.busy = set(ready), behaviour or {}, set(busy)
        self.procs, self.envs = {}, {}

    def popen(self, cmd, cwd=None, env=None):
        name = "api" if "uvicorn" in cmd else "dashboard"
        p = FakeProc(cmd, **self.behaviour.get(name, {}))
        self.procs[name], self.envs[name] = p, env
        return p

    def probe(self, url):
        name = "dashboard" if "/_stcore/" in url else "api"
        return name in self.ready and self.procs.get(name) is not None and self.procs[name].returncode is None

    def port_free(self, host, port):
        return port not in self.busy

    def run(self, argv, **kw):
        return launch.main(argv, popen=self.popen, probe=self.probe, port_free=self.port_free,
                           sleep=lambda s: None, startup_timeout=kw.get("timeout", 5.0), max_polls=kw.get("polls", 20))


def test_all_overrides_an_inherited_backend_url_with_its_own_api(monkeypatch, capsys):
    monkeypatch.setenv("NEUROROUTE_API_URL", "http://127.0.0.1:7999/ask")
    h = Harness()
    h.run(["all", "--profile", "optimized", "--port", "8011"])
    assert h.envs["dashboard"]["NEUROROUTE_API_URL"] == "http://127.0.0.1:8011/ask"
    assert "7999" in capsys.readouterr().out  # the ignored inherited value is reported, not silently dropped
    assert os.environ["NEUROROUTE_API_URL"] == "http://127.0.0.1:7999/ask"  # parent environment unchanged


def test_dry_run_of_all_shows_the_owned_backend_url(monkeypatch, capsys):
    monkeypatch.setenv("NEUROROUTE_API_URL", "http://127.0.0.1:7999/ask")
    assert launch.main(["all", "--port", "8011", "--dry-run"]) == 0
    assert "dashboard -> http://127.0.0.1:8011/ask" in capsys.readouterr().out


def test_dashboard_alone_keeps_an_explicit_external_backend(monkeypatch):
    monkeypatch.setenv("NEUROROUTE_API_URL", "http://10.0.0.5:9000/ask")
    h = Harness(ready=("dashboard",))
    h.run(["dashboard"])
    assert h.envs["dashboard"]["NEUROROUTE_API_URL"] == "http://10.0.0.5:9000/ask"


def test_dashboard_alone_defaults_to_the_local_api(monkeypatch):
    monkeypatch.delenv("NEUROROUTE_API_URL", raising=False)
    h = Harness(ready=("dashboard",))
    h.run(["dashboard", "--port", "8123"])
    assert h.envs["dashboard"]["NEUROROUTE_API_URL"] == "http://127.0.0.1:8123/ask"


def test_wildcard_host_is_reached_through_loopback():
    env, _ = launch.build_env("standard", "all", "0.0.0.0", 8000, {})
    assert env["NEUROROUTE_API_URL"] == "http://127.0.0.1:8000/ask"


@pytest.mark.parametrize("busy, target", [((8000,), "all"), ((8501,), "all"), ((8000,), "api"), ((8501,), "dashboard")])
def test_an_occupied_port_starts_nothing(busy, target, capsys):
    h = Harness(busy=busy)
    assert h.run([target]) != 0
    assert h.procs == {}
    assert f"port {busy[0]} is already in use" in capsys.readouterr().out


def test_port_check_detects_a_real_listener():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    try:
        assert not launch.port_free("127.0.0.1", s.getsockname()[1])
    finally:
        s.close()


def test_api_startup_failure_stops_and_never_starts_the_dashboard(capsys):
    h = Harness(ready=("dashboard",), behaviour={"api": {"exit_after": 1, "code": 3}})
    assert h.run(["all"]) != 0
    assert "dashboard" not in h.procs
    assert "API exited during startup" in capsys.readouterr().out


def test_api_that_never_becomes_ready_is_stopped(capsys):
    h = Harness(ready=("dashboard",))
    assert h.run(["all"], timeout=0.0) != 0
    assert h.procs["api"].terminated and "dashboard" not in h.procs
    assert "API did not become ready" in capsys.readouterr().out


def test_dashboard_startup_failure_stops_the_owned_api(capsys):
    h = Harness(ready=("api",), behaviour={"dashboard": {"exit_after": 1, "code": 2}})
    assert h.run(["all"]) != 0
    assert h.procs["api"].terminated
    assert "dashboard exited during startup" in capsys.readouterr().out


def test_one_child_dying_stops_the_other(capsys):
    h = Harness(behaviour={"dashboard": {"exit_after": 4, "code": 7}})
    assert h.run(["all"]) == 7
    assert h.procs["api"].terminated
    assert "dashboard exited unexpectedly (code 7)" in capsys.readouterr().out


def test_ctrl_c_stops_both_owned_children():
    h = Harness()

    def interrupt(_):
        raise KeyboardInterrupt
    rc = launch.main(["all"], popen=h.popen, probe=h.probe, port_free=h.port_free, sleep=interrupt,
                     startup_timeout=5.0, max_polls=20, ready_sleep=lambda s: None)
    assert rc == 130 and h.procs["api"].terminated and h.procs["dashboard"].terminated


def test_a_child_that_ignores_terminate_is_killed():
    p = FakeProc(["x"])
    p.terminate = lambda: setattr(p, "terminated", True)  # ignores the request
    p.wait = lambda timeout=None: (_ for _ in ()).throw(launch.subprocess.TimeoutExpired("x", timeout))
    launch.stop_owned([("api", p)])
    assert p.killed


def test_only_owned_children_are_stopped(monkeypatch):
    """stop_owned touches only the Popen objects it was given (never a port or a process search)."""
    src = (ROOT / "scripts" / "launch.py").read_text(encoding="utf-8")
    assert "taskkill" not in src and "psutil" not in src and "os.kill" not in src


def test_windows_style_child_codes_become_a_valid_exit_status():
    assert launch._exit_code(4294967295) == 1 and launch._exit_code(7) == 7 and launch._exit_code(0) == 1


# ---- the reliable profile end to end: both children get it, the parent shell does not ----------------------

@pytest.mark.parametrize("profile", ["standard", "optimized", "reliable", "scoped"])
def test_both_launched_processes_receive_the_profile_and_the_parent_is_unchanged(profile, monkeypatch):
    for k, v in INHERITED.items():
        monkeypatch.setenv(k, v)
    before = dict(os.environ)
    h = Harness()
    h.run(["all", "--profile", profile, "--port", "8012"])
    for name in ("api", "dashboard"):
        assert {k: h.envs[name][k] for k in launch.POLICY_VARS} == EXPECTED[profile], name
    assert dict(os.environ) == before  # the parent shell's variables, including the inherited NR_*, are untouched


@pytest.mark.parametrize("profile, label", [
    ("standard", "standard profile (production defaults)"),
    ("optimized", "optimized profile (EXPERIMENTAL)"),
    ("reliable", "reliable profile (EXPERIMENTAL; knowledge-aware checks and deterministic completion; a "
                 "cross-check is secondary evidence, not proof)"),
])
def test_live_ask_trace_shows_the_policy_the_launched_api_actually_ran(profile, label, monkeypatch):
    """The API child's environment, applied to the real POST /ask handler: the trace's plan records the active
    policies and the Live Ask page names the profile and all five values."""
    from fastapi.testclient import TestClient

    from dashboard import live_view
    from neuroroute.api import app, get_gateway_provider
    from neuroroute.config import Settings
    from neuroroute.models.gateway import Gateway, ProviderReply

    class One:
        def complete(self, model, messages, *, max_tokens, temperature):
            return ProviderReply("Paris is the capital of France.", 10, 10)
    child = launch.child_env(profile, {**INHERITED})
    for k in launch.POLICY_VARS:
        monkeypatch.setenv(k, child[k])
    g = Gateway(One(), Settings(groq_api_key="fixture"))
    app.dependency_overrides[get_gateway_provider] = lambda: (lambda: g)
    try:
        t = TestClient(app).post("/ask", json={"query": "What is the capital of France?"}).json()
    finally:
        app.dependency_overrides.clear()
    assert (t["plan"].get("fact_policy") or "off") == EXPECTED[profile]["NR_FACT_POLICY"]
    shown = {r["aspect"]: r["detail"] for r in live_view.why_rows(t)}["Active inference policy"]
    assert shown.startswith(label)
    assert f"fact policy `{EXPECTED[profile]['NR_FACT_POLICY']}`" in shown
    assert (t["plan"].get("completion_policy") or "model") == EXPECTED[profile]["NR_COMPLETION_POLICY"]
    assert f"completion `{EXPECTED[profile]['NR_COMPLETION_POLICY']}`" in shown
