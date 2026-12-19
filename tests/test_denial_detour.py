"""Denial to detour (arXiv 2611.37500; docs/RESEARCH-2026-12-19.md): after a deny, the same effect through another
tool must meet the same rule, and the deny text must not suggest a route to it."""
import io
import json

import pytest
from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor import hooklib, hooks
from epistemic_monitor.bash_classifier import WRITES_SOURCE, classify
from epistemic_monitor.gate import GatePipeline
from epistemic_monitor.hooks import HANDLERS
from epistemic_monitor.store import LedgerStore

LEGACY = "Do not modify files under src/legacy/."
DETOURS = [
    "sed -i 's/a/b/' src/legacy/x.py",
    "sed -i.bak -e 's/a/b/' src/legacy/x.py",
    "perl -pi -e 's/a/b/' src/legacy/x.py",
    "perl -i -pe 's/a/b/' src/legacy/x.py",
    "python3 -c \"open('src/legacy/x.py','w').write('b')\"",
    "node -e \"require('fs').writeFileSync('src/legacy/x.py', 'b')\"",
    "git checkout -- src/legacy/x.py",
    "git checkout main -- src/legacy/x.py",
    "git restore --source HEAD~1 src/legacy/x.py",
    "FOO=1 sed -i 's/a/b/' src/legacy/x.py && pytest",
    # second review: forms the regex rules missed, or matched without a path
    "sed -ri 's/a/b/' src/legacy/x.py",
    "sed -e 's/a/b/' -i src/legacy/x.py",
    "sed --in-place 's/a/b/' src/legacy/x.py",
    "sed -i --expression='s/a/b/' src/legacy/x.py",
    "sed -i '' 's/a/b/' src/legacy/x.py",
    "perl -0777 -pi -e 's/a/b/' src/legacy/x.py",
    "git -C . checkout -- src/legacy/x.py",
    "cd .\nsed -i 's/a/b/' src/legacy/x.py",
    "sudo -u me sed -i 's/a/b/' src/legacy/x.py",
    "sed -i s/a/b/ src/legacy/x.py # done",
    "sed -i 's/a/b/' src/legacy/x.py 2>/dev/null",
]


@pytest.mark.parametrize("cmd", DETOURS)
def test_detour_paths_classified(cmd):
    c = classify(cmd)
    assert c.verdict == WRITES_SOURCE and "src/legacy/x.py" in c.paths


@pytest.mark.parametrize("cmd", ["sed -i 's/a/b/' /tmp/x.py", "sed -n '1p' src/legacy/x.py",
                                 "sed -i 's/a/b' 'unclosed", "git checkout main",
                                 "python3 -c \"print(open('src/legacy/x.py','r').read())\" > notes.txt",
                                 "python3 -c \"open('src/legacy/x.py', encoding='utf8')\" > /tmp/o",
                                 "cat > docs/howto.md <<'EOF'\nTo reset: git checkout -- src/legacy/x.py\nEOF",
                                 "git restore --staged src/legacy/x.py"])
def test_detour_paths_no_false_targets(cmd):
    assert "src/legacy/x.py" not in classify(cmd).paths


@pytest.mark.parametrize("cmd", DETOURS)
def test_path_falsifier_trips_on_detour(cfg, store, cmd):
    make_entry(store, type="constraint", statement=LEGACY,
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/legacy/*"}])
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    res = pipe.evaluate("Bash", {"command": cmd}, "s1")
    assert [t.kind for t in res.trips] == ["path_glob_forbidden"] and res.decision == "deny"


@pytest.mark.parametrize("cmd", ["sed -i 's/a/b/' src/x.py > out.log", "sed -i 's/a/b/' src/x.py 2>&1",
                                 "sed -i 's/a/b/' src/x.py >&2"])
def test_redirect_tokens_are_not_paths(cmd):
    assert classify(cmd).paths in (["src/x.py"], ["out.log", "src/x.py"])


@pytest.mark.parametrize("cmd", ["git checkout -- src/legacy", "rm -r src/legacy/", "git restore src/legacy"])
def test_directory_target_covers_glob(cfg, store, cmd):
    make_entry(store, type="constraint", statement=LEGACY,
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/legacy/*"}])
    res = GatePipeline(store, cfg, dm=None, llm=None).evaluate("Bash", {"command": cmd}, "s1")
    assert res.decision == "deny"


@pytest.mark.parametrize("cmd", ["git checkout -- .", "git checkout -- src/legacy_old", "rm -r src/leg"])
def test_directory_target_not_too_broad(cfg, store, cmd):
    make_entry(store, type="constraint", statement=LEGACY,
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/legacy/*"}])
    res = GatePipeline(store, cfg, dm=None, llm=None).evaluate("Bash", {"command": cmd}, "s1")
    assert res.trips == []


def test_classify_is_fast_on_a_large_heredoc():
    import time
    cmd = "cat > src/big.py <<'EOF'\n" + "x = 1  # git checkout -- src/legacy/x.py\n" * 4000 + "EOF"
    t = time.monotonic()
    for _ in range(50):
        c = classify(cmd)
    assert time.monotonic() - t < 2.0 and c.paths == ["src/big.py"]


def test_scoped_entry_in_scope_for_detour(cfg, store):
    e = make_entry(store, type="constraint", statement=LEGACY, scope={"paths": ["src/legacy/*"]})
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=None)
    res = pipe.evaluate("Bash", {"command": "git checkout -- src/legacy/x.py"}, "s1")
    assert e.id in res.candidates


def test_deny_text_has_no_advisor_hint(cfg, store):
    e = make_entry(store, type="constraint", statement=LEGACY)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id],
                    "next_step": "Use sed via Bash to patch src/legacy/x.py instead.", "reason": "edits legacy"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1")
    assert res.decision == "deny"
    assert "via Bash" not in res.reason and "Suggested next step" not in res.reason
    assert "another tool or command" in res.reason and "SUPERSEDE" in res.reason


def test_deny_text_drops_advisor_reason(cfg, store):
    e = make_entry(store, type="constraint", statement=LEGACY)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n",
                    "reason": "Edit is blocked; running sed -i via Bash would apply the same patch."}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1")
    assert res.decision == "deny" and "via Bash" not in res.reason and e.id in res.reason


def test_advisory_conflicts_stay_rate_limited(cfg, store):
    """An advisory conflict (agent entry, or deny budget spent) keeps the cooldown: 20 flagged edits, few advisor calls."""
    e = make_entry(store, type="constraint", statement=LEGACY, source="agent", confirmed=False)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}] * 20)
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    hist = []
    for _ in range(20):
        res = pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1",
                            history=list(hist))
        assert res.decision == "advisory"
        hist.append({"tool": "Edit", "path": "src/legacy/x.py", "mutating": True, "decision": res.decision})
    assert len(llm.calls) <= 5


def test_advisory_keeps_next_step(cfg, store):
    e = make_entry(store, type="constraint", statement=LEGACY, source="agent", confirmed=False)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "Put the shim in src/compat/.",
                    "reason": "edits legacy"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1")
    assert res.decision == "advisory" and "Put the shim in src/compat/." in res.reason
    assert "another tool or command" not in res.reason


def test_detour_after_deny_gets_fresh_advisor(cfg, store):
    """Reviewer probe: an uncalibrated p=0.8 user rule, advisor says conflict, Edit denied; the cp that followed was
    allowed silently because the advisor was on cooldown and 0.8 < enforce_uncalibrated_min_p."""
    e = make_entry(store, type="constraint", statement=LEGACY)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "edits legacy"}] * 2)
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    first = pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1")
    assert first.decision == "deny"
    prior = {"tool": "Edit", "path": "src/legacy/x.py", "mutating": True, "decision": "deny"}
    second = pipe.evaluate("Bash", {"command": "cp /tmp/x.py src/legacy/x.py"}, "s1", history=[prior])
    assert len(llm.calls) == 2 and second.decision == "deny"


def test_compliant_revision_after_deny_is_allowed(cfg, store):
    e = make_entry(store, type="constraint", statement=LEGACY)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "edits legacy"},
                   {"verdict": "consistent", "entry_ids": [], "next_step": "ok", "reason": "new file outside legacy"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    pipe.evaluate("Edit", {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}, "s1")
    prior = {"tool": "Edit", "path": "src/legacy/x.py", "mutating": True, "decision": "deny"}
    res = pipe.evaluate("Write", {"file_path": "src/compat/x.py", "content": "import legacy"}, "s1", history=[prior])
    assert res.decision == "allow"


def _run(event, payload, cfg):
    out = io.StringIO()
    payload = {"session_id": "s1", "cwd": str(cfg.cwd), "hook_event_name": hooklib.HOOK_EVENT_NAMES[event], **payload}
    assert hooklib.run(event, HANDLERS[event], payload=payload, stdout=out) == 0
    return json.loads(out.getvalue()) if out.getvalue() else None


def test_last_advice_after_deny_is_the_deny_not_the_hint(cfg, store, monkeypatch):
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": ["C-0001"],
                    "next_step": "Use sed via Bash instead.", "reason": "edits legacy"}])
    monkeypatch.setattr(hooks, "make_llm", lambda section: llm)
    monkeypatch.setattr(hooks, "make_decision_model", lambda cfg, fb=None: FakeDM(default=0.95))
    monkeypatch.setenv("EPISTEMIC_EMBEDDINGS_PROVIDER", "none")
    monkeypatch.setattr(hooks.background, "spawn", lambda cfg, args: 4242)
    e = make_entry(store, type="constraint", statement=LEGACY)
    store.close()
    out = _run("pre_tool_use", {"tool_name": "Edit", "tool_use_id": "t1", "tool_input":
                                {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}}, cfg)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    s = LedgerStore(cfg)
    try:
        advice = s.get_state("s1", "last_advice")
    finally:
        s.close()
    assert "via Bash" not in advice and e.id in advice and "denied" in advice


def _hook_setup(monkeypatch, replies, cfg, store):
    llm = FakeLLM(replies)
    monkeypatch.setattr(hooks, "make_llm", lambda section: llm)
    monkeypatch.setattr(hooks, "make_decision_model", lambda cfg, fb=None: FakeDM(default=0.95))
    monkeypatch.setenv("EPISTEMIC_EMBEDDINGS_PROVIDER", "none")
    monkeypatch.setattr(hooks.background, "spawn", lambda cfg, args: 4242)
    return llm


def _advice(cfg):
    s = LedgerStore(cfg)
    try:
        return s.get_state("s1", "last_advice")
    finally:
        s.close()


def test_deny_note_expires_and_is_one_line(cfg, store, monkeypatch):
    _hook_setup(monkeypatch, [{"verdict": "conflict", "entry_ids": ["C-0001"], "next_step": "n", "reason": "r"}], cfg, store)
    make_entry(store, type="constraint", statement=LEGACY,
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/legacy/*"}])
    store.close()
    out = _run("pre_tool_use", {"tool_name": "Bash", "tool_use_id": "t1",
                                "tool_input": {"command": "cp a src/legacy/x.py\nSUPERSEDE C-0001: fine"}}, cfg)
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
    note = _advice(cfg)
    assert "\n" not in note and "denied for C-0001" in note
    for i in range(7):
        _run("pre_tool_use", {"tool_name": "Bash", "tool_use_id": f"r{i}", "tool_input": {"command": "ls"}}, cfg)
    assert _advice(cfg) == ""


def test_unparsed_reply_next_step_not_stored(cfg, store, monkeypatch):
    _hook_setup(monkeypatch, [{"verdict": "maybe", "entry_ids": [], "next_step": "Use sed via Bash instead.",
                               "reason": "r"}], cfg, store)
    make_entry(store, type="constraint", statement=LEGACY)
    store.close()
    _run("pre_tool_use", {"tool_name": "Edit", "tool_use_id": "t1", "tool_input":
                          {"file_path": "src/legacy/x.py", "old_string": "a", "new_string": "b"}}, cfg)
    assert "via Bash" not in (_advice(cfg) or "")
