from helpers import make_entry

from epistemic_monitor.drift import drift_check, fingerprint, rebaseline
from epistemic_monitor.feedback import feedback_report


def _premise(store, root, source="agent", **kw):
    (root / "a.py").write_text("x = 1\n")
    e = make_entry(store, type="premise", statement="a.py defines x", source=source, confirmed=False,
                   scope={"paths": ["a.py"]}, **kw)
    store._apply_event({"event": "entry_update", "id": e.id, "fields": {"scope_fingerprint": fingerprint(root, ["a.py"])}})
    return e


def test_fingerprint_skips_globs_and_escapes(tmp_path):
    (tmp_path / "f.txt").write_text("hi")
    assert set(fingerprint(tmp_path, ["f.txt", "src/**", "../x"])) == {"f.txt"}


def test_drift_moves_agent_premise_and_rebaseline_restores(store, cfg):
    e = _premise(store, cfg.cwd)
    assert drift_check(store, cfg.cwd) == []
    (cfg.cwd / "a.py").write_text("x = 2\n")
    assert drift_check(store, cfg.cwd) == [e.id]
    assert store.get_entry(e.id).status == "unknown_current"
    assert store.resolve(e.id, keep=True)
    rebaseline(store, cfg.cwd, e.id)
    assert drift_check(store, cfg.cwd) == []


def test_drift_never_touches_user_entries(store, cfg):
    e = _premise(store, cfg.cwd, source="user")
    (cfg.cwd / "a.py").write_text("changed")
    assert drift_check(store, cfg.cwd) == []
    assert store.get_entry(e.id).status == "active"


def test_drift_never_touches_confirmed_entries(store, cfg):
    e = _premise(store, cfg.cwd)
    assert store.confirm(e.id, by="user")
    (cfg.cwd / "a.py").write_text("changed")
    assert drift_check(store, cfg.cwd) == []
    assert store.get_entry(e.id).status == "active"


def test_feedback_report_is_read_only_signal():
    gates = [{"kind": "gate", "flagged": ["D-0001"], "tool_use_id": f"t{i}"} for i in range(3)]
    ivs = gates + [{"kind": "supersede", "entry": "D-0001", "by": "user", "ok": True}]
    rep = feedback_report(ivs, [{"tool_use_id": "t0", "label": "ok"}, {"tool_use_id": "t1", "label": "ok"}])
    assert rep["candidates_for_review"] == [{"entry": "D-0001", "flags": 3}]
    assert rep["tighten"][0]["entry"] == "D-0001"
    assert feedback_report(gates[:2])["candidates_for_review"] == []


def test_why_report_joins_gate_to_entry_and_later_supersession(store):
    from epistemic_monitor.feedback import why_report
    make_entry(store, statement="Use MongoDB.")
    make_entry(store, statement="Use PostgreSQL.")
    gate = {"kind": "gate", "tool_use_id": "tu1", "decision": "deny", "tool": "Bash", "ts": "2000-01-01T00:00:00+00:00",
            "flagged": ["D-0001"], "scoped_entries": ["D-0001", "D-0002"], "scores": {"D-0001": {"p_conflict": 0.9}}}
    assert store.supersede("D-0001", "D-0002", "switched", by="user")
    rep = why_report([gate], "tu1", store.get_entry)
    rows = {r["entry"]: r for r in rep["entries"]}
    assert rep["decision"] == "deny" and set(rows) == {"D-0001", "D-0002"}
    assert rows["D-0001"]["flagged"] and rows["D-0001"]["p_conflict"] == 0.9 and rows["D-0001"]["status"] == "superseded"
    assert rows["D-0001"]["later"][0]["by"] == "D-0002" and rows["D-0002"]["later"] == []
    assert why_report([gate], "nope", store.get_entry) is None


# ---- 2026-12-02: read-time premise checks (DCM 2611.40585), the carried drift gaps

import io
import json

from epistemic_monitor import hooklib, hooks
from epistemic_monitor.hooks import HANDLERS
from epistemic_monitor.pinning import render_briefing
from epistemic_monitor.store import LedgerStore


def _hook(event, payload, cfg):
    out = io.StringIO()
    payload = {"session_id": "s1", "cwd": str(cfg.cwd), "hook_event_name": hooklib.HOOK_EVENT_NAMES[event], **payload}
    assert hooklib.run(event, HANDLERS[event], payload=payload, stdout=out) == 0
    return json.loads(out.getvalue()) if out.getvalue() else None


def _drift_on(monkeypatch, cfg=None):
    monkeypatch.setenv("EPISTEMIC_DRIFT_ENABLED", "true")   # hooks load their own config
    if cfg is not None:
        cfg.values.setdefault("drift", {})["enabled"] = True
    monkeypatch.setenv("EPISTEMIC_EMBEDDINGS_PROVIDER", "none")


def test_compact_session_start_checks_drift_before_injecting_the_pin(store, cfg, monkeypatch):
    _drift_on(monkeypatch)
    e = _premise(store, cfg.cwd)
    hooks.write_pinned(cfg, store)
    store.close()
    assert e.id in cfg.pinned_path.read_text()
    (cfg.cwd / "a.py").write_text("x = 2\n")
    out = _hook("session_start", {"source": "compact"}, cfg)
    assert out is None or e.id not in out["hookSpecificOutput"]["additionalContext"]
    assert e.id not in cfg.pinned_path.read_text()
    s = LedgerStore(cfg)
    try:
        assert s.get_entry(e.id).status == "unknown_current" and s.get_entry(e.id).review_reason == "file_drift"
    finally:
        s.close()


def test_startup_drift_refreshes_pin_and_labels_the_review_item(store, cfg, monkeypatch):
    _drift_on(monkeypatch)
    e = _premise(store, cfg.cwd)
    make_entry(store, statement="Keep x small.")   # something stays active, so the briefing renders
    hooks.write_pinned(cfg, store)
    store.close()
    (cfg.cwd / "a.py").write_text("x = 2\n")
    text = _hook("session_start", {"source": "startup"}, cfg)["hookSpecificOutput"]["additionalContext"]
    assert f"- {e.id}:" in text and "has changed since: may be stale" in text
    assert e.id not in cfg.pinned_path.read_text()


def test_post_compact_does_not_repin_a_drifted_premise(store, cfg, monkeypatch):
    _drift_on(monkeypatch)
    monkeypatch.setenv("EPISTEMIC_AUDIT_ENTAILMENT_CHECK", "false")
    e = _premise(store, cfg.cwd)
    store.close()
    (cfg.cwd / "a.py").write_text("x = 2\n")
    _hook("post_compact", {"trigger": "auto", "compact_summary": "nothing"}, cfg)
    assert e.id not in cfg.pinned_path.read_text()


def test_drift_moves_agent_dependents_and_spares_user_ones(store, cfg):
    p = _premise(store, cfg.cwd)
    dep = make_entry(store, statement="Read x from a.py.", source="agent", confirmed=False, depends_on=[p.id])
    udep = make_entry(store, statement="Never rename x.", type="constraint", depends_on=[p.id])
    (cfg.cwd / "a.py").write_text("x = 2\n")
    assert set(drift_check(store, cfg.cwd)) == {p.id, dep.id}
    assert store.get_entry(dep.id).status == "unknown_current" and store.get_entry(dep.id).review_reason == "premise_drift"
    assert store.get_entry(udep.id).status == "active"
    assert any(i.get("kind") == "cascade_skipped" and udep.id in i["entries"] for i in store.recent_interventions(20))
    text = render_briefing(store.active_entries(), store.needs_review(), 25, 10000)
    assert "depends on a premise whose file changed" in text
    # keeping it clears the reason, and the reason survives a rebuild from the event log until then
    store.rebuild_from_events()
    assert store.get_entry(p.id).review_reason == "file_drift"
    assert store.resolve(p.id, keep=True) and store.get_entry(p.id).review_reason == ""


def test_cli_premise_add_gets_a_fingerprint_unless_user(cfg, monkeypatch, capsys):
    from epistemic_monitor import cli
    _drift_on(monkeypatch, cfg)
    (cfg.cwd / "a.py").write_text("x = 1\n")
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    cli.main(["ledger", "add", "--type", "premise", "--statement", "a.py defines x", "--path", "a.py"])
    cli.main(["ledger", "add", "--type", "premise", "--statement", "a.py is the entry point", "--path", "a.py", "--user"])
    s = LedgerStore(cfg)
    try:
        agent, user = sorted(s.entries(None), key=lambda e: e.id)
        assert set(agent.scope_fingerprint) == {"a.py"} and user.scope_fingerprint == {}
    finally:
        s.close()


def test_drift_cascade_is_transitive_and_keep_preserves_the_premise_edge(store, cfg):
    # review 2026-12-02: D5 the cascade went one level deep; D4 keeping a dependent dropped its edge to the premise
    p = _premise(store, cfg.cwd)
    d1 = make_entry(store, statement="Read x from a.py.", source="agent", confirmed=False, depends_on=[p.id])
    d2 = make_entry(store, statement="Cache x per request.", source="agent", confirmed=False, depends_on=[d1.id])
    store._apply_event({"event": "entry_update", "id": p.id, "fields": {"depends_on": [d2.id]}})   # a cycle
    (cfg.cwd / "a.py").write_text("x = 2\n")
    assert set(drift_check(store, cfg.cwd)) == {p.id, d1.id, d2.id}
    assert store.resolve(d1.id, keep=True)
    assert store.get_entry(d1.id).depends_on == [p.id]
