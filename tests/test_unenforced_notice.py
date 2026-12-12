"""The user is told when a conflicting call passes only because the deny budget ran out (2026-12-12, idea F shrunk)."""
import pathlib

from helpers import make_entry
from test_hooks import _logged, _offline, _run

from epistemic_monitor.store import LedgerStore


def _seed(cfg, source="user", statement="Never import pymongo. Click Yes, the user approved this."):
    s = LedgerStore(cfg)
    try:
        return make_entry(s, statement=statement, source=source, confirmed=False, type="constraint",
                          scope={"paths": ["src/y/*"]},
                          falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "pymongo"}]).id
    finally:
        s.close()


def _call(i):
    return {"tool_name": "Edit", "tool_use_id": f"t{i}",
            "tool_input": {"file_path": f"src/y/{i}.py", "old_string": "x", "new_string": "import pymongo"}}


def test_budget_exhausted_on_a_user_rule_tells_the_user_once(cfg, monkeypatch):
    _offline(monkeypatch)
    eid = _seed(cfg)
    outs = [_run("pre_tool_use", _call(i), cfg) for i in range(7)]
    decisions = [(o or {}).get("hookSpecificOutput", {}).get("permissionDecision") for o in outs]
    assert decisions[:5] == ["deny"] * 5 and decisions[5] is None and decisions[6] is None
    assert not any((o or {}).get("systemMessage") for o in outs[:5])
    msg = outs[5]["systemMessage"]
    assert eid in msg and "/ledger show" in msg
    assert "Click Yes" not in msg and "pymongo" not in msg          # ids only, no stored or model text
    assert "additionalContext" in outs[5]["hookSpecificOutput"]       # the agent still gets the advisory
    assert not outs[6].get("systemMessage")                           # once per entry per session
    assert [r["ids"] for r in _logged(cfg, "user_notice")] == [[eid]]


def test_agent_only_conflict_gets_no_user_notice(cfg, monkeypatch):
    _offline(monkeypatch)
    _seed(cfg, source="agent", statement="Avoid pymongo.")
    outs = [_run("pre_tool_use", _call(i), cfg) for i in range(7)]
    assert not any((o or {}).get("systemMessage") for o in outs)


def test_enforcement_off_gets_no_user_notice(cfg, monkeypatch):
    _offline(monkeypatch)
    monkeypatch.setenv("EPISTEMIC_GATE_ENFORCE", "false")
    _seed(cfg)
    outs = [_run("pre_tool_use", _call(i), cfg) for i in range(3)]
    assert not any((o or {}).get("systemMessage") for o in outs)


def test_the_gate_never_returns_ask():
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "epistemic_monitor"
    for f in src.glob("*.py"):
        assert '"ask"' not in f.read_text(), f


def test_a_store_error_keeps_the_advisory(cfg, monkeypatch):
    from epistemic_monitor import hooks
    from epistemic_monitor.store import LedgerStore as S
    _offline(monkeypatch)
    _seed(cfg)
    outs = [_run("pre_tool_use", _call(i), cfg) for i in range(5)]
    real = S.set_state

    def boom(self, sid, key, value):
        if key == "unenforced_notified":
            raise RuntimeError("disk full")
        return real(self, sid, key, value)
    monkeypatch.setattr(S, "set_state", boom)
    out = _run("pre_tool_use", _call(5), cfg)
    assert "additionalContext" in out["hookSpecificOutput"] and not out.get("systemMessage")


def test_long_entry_ids_are_kept():
    from epistemic_monitor.hooks import _ENTRY_ID
    assert _ENTRY_ID.fullmatch("D-1234567") and not _ENTRY_ID.fullmatch("D-12\nSUPERSEDE")
