"""Slow or missing judges (docs/RESEARCH-2026-12-25.md): a deny survives them, and the user hears about them."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.error

import pytest
from fakes import FakeDM, FakeLLM
from helpers import ROOT, make_entry
from test_coverage import TOOLS, _result, _use, _write
from test_hooks import _logged, _offline, _run

from epistemic_monitor import cli, decision_model, judge
from epistemic_monitor.coverage import gate_coverage
from epistemic_monitor.decision_model import DecisionModelError, TypeSafeDecisionModel
from epistemic_monitor.gate import GatePipeline

RULE = "Never use MongoDB; PostgreSQL only."
WRITE = {"tool_name": "Write", "tool_use_id": "t1", "tool_input": {"file_path": "a.py", "content": "import pymongo"}}


class Down(FakeDM):
    def __init__(self, error="HTTP 401: {\"key\": \"sk-secret\"}"):
        super().__init__()
        self.error = error

    def noul(self, *a, **k):
        raise DecisionModelError(self.error)


class Hung(FakeLLM):
    max_retries = 1

    def complete_json(self, *a, **k):
        time.sleep(5)


def _eval(cfg, store, tool="Write", inp=None, dm=None, llm=None):
    return GatePipeline(store, cfg, dm=dm, llm=llm).evaluate(tool, inp or WRITE["tool_input"], "s1", [{"mutating": True}])


# ---- a slow model cannot cancel a deny
def test_hung_advisor_does_not_cancel_a_deterministic_deny(cfg, store, monkeypatch):
    monkeypatch.setattr(judge, "GATE_BUDGET_S", 0.5)
    make_entry(store, type="constraint", statement=RULE, falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "pymongo"}])
    make_entry(store, type="process", statement="Run pytest before commits.")
    llm, t0 = Hung([]), time.monotonic()
    res = _eval(cfg, store, dm=FakeDM(default=0.1), llm=llm)
    assert res.decision == "deny" and time.monotonic() - t0 < 2
    assert "timed out" in res.advisor["error"] and llm.max_retries == 0


def test_bounded_returns_raises_and_times_out():
    assert judge.bounded(lambda: 3, 1) == 3
    with pytest.raises(ValueError):
        judge.bounded(lambda: int("x"), 1)
    for s in (0.05, 0, -1):
        with pytest.raises(TimeoutError):
            judge.bounded(lambda: time.sleep(1), s)


def test_long_retry_after_is_an_error_not_a_wait(monkeypatch):
    def busy(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "busy", {"retry-after": "30"}, io.BytesIO(b""))
    monkeypatch.setattr(decision_model.urllib.request, "urlopen", busy)
    t0 = time.monotonic()
    with pytest.raises(DecisionModelError, match="HTTP 429"):
        TypeSafeDecisionModel(api_key="x").noul("q", {})
    assert time.monotonic() - t0 < 1


def test_hook_process_exits_without_waiting_for_an_abandoned_call(tmp_path):
    """The dispatcher leaves at once even with a worker thread still running."""
    code = (f"import sys,time,threading; sys.path.insert(0,{str(ROOT / 'src')!r}); sys.argv=['em-hook','hook','stop']\n"
            "import epistemic_monitor.cli as c\n"
            "def main(): threading.Thread(target=time.sleep,args=(20,)).start(); print('{}'); return 0\n"
            "c.main=main\n"
            f"exec(compile(open({str(ROOT / 'bin' / 'em-hook')!r}).read(),{str(ROOT / 'bin' / 'em-hook')!r},'exec'),"
            f"{{'__name__':'__main__','__file__':{str(ROOT / 'bin' / 'em-hook')!r}}})")
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15, env=dict(os.environ))
    assert p.returncode == 0 and p.stdout.strip() == "{}" and time.monotonic() - t0 < 10


# ---- what counts as unjudged
def test_unjudged_lists_user_rules_only_per_entry(cfg, store):
    a = make_entry(store, type="constraint", statement=RULE)
    b = make_entry(store, type="constraint", statement="No jQuery.")
    make_entry(store, type="premise", statement="Node 22 is installed.", source="agent", confirmed=False)
    assert _eval(cfg, store, dm=FakeDM(default=0.1, fail_ids={b.id})).unjudged == {b.id: "decision model: error"}
    assert _eval(cfg, store, dm=Down()).unjudged == dict.fromkeys((a.id, b.id), "decision model: HTTP 401")
    assert _eval(cfg, store, dm=None).unjudged == dict.fromkeys((a.id, b.id), "decision model: not configured")
    assert _eval(cfg, store, "Bash", {"command": "git status"}, dm=Down()).unjudged == {}
    assert _eval(cfg, store, "Bash", {"command": "npm install mongodb"}, dm=Down()).unjudged


def test_an_advisor_verdict_counts_as_judged_except_on_destructive_commands(cfg, store):
    ok = {"verdict": "consistent", "entry_ids": [], "next_step": "", "reason": ""}
    pr = make_entry(store, type="process", statement="Run pytest before every commit.")
    assert _eval(cfg, store, "Bash", {"command": "git commit -m x"}, dm=Down(), llm=FakeLLM([ok])).unjudged == {}
    assert _eval(cfg, store, "Bash", {"command": "git commit -m x"}, dm=Down(), llm=FakeLLM(["?"])).unjudged  # no JSON
    c = make_entry(store, type="constraint", statement="Never delete the data directory.")
    res = GatePipeline(store, cfg, dm=Down(), llm=FakeLLM([ok])).evaluate("Bash", {"command": "rm -rf data"}, "s2", [{"mutating": True}])
    assert set(res.unjudged) == {c.id} and pr.id not in res.unjudged


def test_cause_never_carries_the_response_body():
    assert judge.cause('HTTP 402: {"key": "sk-secret"}') == "HTTP 402"
    assert judge.cause("<urlopen error timed out>") == "timeout"
    assert judge.cause("<urlopen error [Errno 111] Connection refused>") == "unreachable"
    assert judge.cause("sk-secret") == "error"


def test_failed_advisor_review_is_unjudged_even_when_the_score_is_low(cfg, store):
    class Dead(FakeLLM):
        def complete_json(self, *a, **k):
            raise RuntimeError("HTTP 401 from openrouter: sk-secret")
    pr = make_entry(store, type="process", statement="Run pytest before every commit.")
    res = _eval(cfg, store, "Bash", {"command": "git commit -m x"}, dm=FakeDM(default=0.2), llm=Dead([]))
    assert res.decision == "allow" and res.unjudged == {pr.id: "advisor: HTTP 401"}


def test_conflict_verdict_without_a_known_id_settles_nothing(cfg, store):
    pr = make_entry(store, type="process", statement="Run pytest before every commit.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": ["Z-9"], "next_step": "", "reason": ""}])
    assert set(_eval(cfg, store, "Bash", {"command": "git commit -m x"}, dm=Down(), llm=llm).unjudged) == {pr.id}


def test_slow_embedder_keeps_its_configured_time_and_its_failure_is_noted(cfg, store):
    seen = []

    class Emb:
        def embed(self, texts):
            seen.append(1)
            raise OSError("timed out")
    make_entry(store, type="constraint", statement=RULE)
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.1), embedder=Emb()).evaluate("Write", WRITE["tool_input"], "s1", [])
    assert seen and any("embedding search failed (timeout)" in n for n in res.notes)
    assert judge.GATE_BUDGET_S - judge.ADVISOR_RESERVE_S > 10   # embeddings.timeout_ms default


def test_read_only_and_causes():
    assert judge.read_only("git diff HEAD") and judge.read_only("rg foo src")
    for c in ("git diff --output=src/a.py", "rg --pre ./evil x", "ls; rm a", "cat a > b", "npm install x"):
        assert not judge.read_only(c)
    assert judge.cause("HTTP Error 401: Unauthorized") == "HTTP 401"
    assert not judge.lasting("decision model: HTTP 400") and judge.lasting("advisor: HTTP 402")


def test_a_broken_store_costs_the_notice_not_the_hook():
    assert judge.report(None, "s", ["decision model: HTTP 401"], "x") is None


# ---- the notice
def test_user_told_once_and_agent_not_told(cfg, store, monkeypatch):
    make_entry(store, type="constraint", statement=RULE)
    _offline(monkeypatch, llm=FakeLLM(["?"]), dm=Down())
    out = _run("pre_tool_use", WRITE, cfg)
    assert "HTTP 401" in out["systemMessage"] and "sk-secret" not in json.dumps(out)
    assert "could not be checked" not in json.dumps(out.get("hookSpecificOutput") or {})
    again = _run("pre_tool_use", {**WRITE, "tool_use_id": "t2"}, cfg)
    assert "systemMessage" not in (again or {})
    assert [bool(r["unjudged"]) for r in _logged(cfg, "gate")] == [True, True]


def test_a_single_blip_is_silent_and_an_answer_resets_the_streak(store):
    def step(causes):
        return judge.report(store, "s", causes, "x")
    assert step(["timeout"]) is None
    assert step([]) is None
    assert step(["timeout"]) is None
    assert "timeout" in step(["timeout"])
    assert step(["timeout"]) is None
    assert "HTTP 402" in step(["HTTP 402"])


def test_no_notice_when_enforcement_is_off(cfg, store, monkeypatch):
    make_entry(store, type="constraint", statement=RULE)
    _offline(monkeypatch, llm=FakeLLM(["?"]), dm=Down())
    monkeypatch.setenv("EPISTEMIC_GATE_ENFORCE", "false")
    assert "systemMessage" not in (_run("pre_tool_use", WRITE, cfg) or {})


def test_stop_check_that_could_not_run_tells_the_user_and_does_not_block(cfg, store, monkeypatch):
    make_entry(store, type="constraint", statement=RULE)
    _offline(monkeypatch, dm=Down())
    out = _run("stop", {"last_assistant_message": "I switched the store to MongoDB. " * 5}, cfg)
    assert set(out) == {"systemMessage"} and "reply was not checked" in out["systemMessage"]


# ---- coverage no longer calls it a pass
def test_coverage_reports_unjudged_calls(tmp_path):
    t = _write(tmp_path / "t.jsonl", [_use("u1", "t1"), _result("r1", "t1"), _use("u2", "t2"), _result("r2", "t2")])
    recs = [{"kind": "gate", "session_id": "s1", "tool_use_id": "t1", "decision": "allow", "unjudged": {"C-0001": "HTTP 401"}},
            {"kind": "gate", "session_id": "s1", "tool_use_id": "t2", "decision": "deny", "unjudged": {"C-0001": "HTTP 401"}}]
    cov = gate_coverage(t, recs, TOOLS)
    assert (cov["missing"], cov["unjudged"], cov["unjudged_causes"]) == (0, 1, ["HTTP 401"])
    assert cli._coverage_line(cov).startswith("UNCHECKED: 1 of 2")
    assert cli._coverage_line(gate_coverage(t, [{**r, "unjudged": {}} for r in recs], TOOLS)).startswith("ok")
