"""A broken monitor repairs itself or says so (docs/RESEARCH-2027-01-01.md, idea A). Every hook fails open, so before
this a damaged index or a typo in the config switched enforcement off and nobody was told."""
import fcntl
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

import pytest

from epistemic_monitor import hooks
from epistemic_monitor.config import load_config
from epistemic_monitor.hooklib import run
from epistemic_monitor.schema import Entry
from epistemic_monitor.store import LedgerStore
from helpers import ROOT, make_entry

RULE = dict(type="constraint", statement="Never modify files under src/legacy.",
            falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/legacy/**"}])
OFFLINE = {"EPISTEMIC_DECISION_MODEL_PROVIDER": "none", "EPISTEMIC_ADVISOR_PROVIDER": "none",
           "EPISTEMIC_EXTRACTOR_PROVIDER": "none", "EPISTEMIC_EMBEDDINGS_PROVIDER": "none"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for k, v in OFFLINE.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(hooks, "_dm_for", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "_advisor_for", lambda *a, **k: None)


@pytest.fixture
def ruled(cfg):
    s = LedgerStore(cfg)
    make_entry(s, **RULE)
    s.close()
    return cfg


def write(cfg, sid="s1", path="src/legacy/a.py"):
    return {"session_id": sid, "cwd": str(cfg.cwd), "tool_name": "Write", "tool_use_id": "t",
            "tool_input": {"file_path": str(cfg.cwd / path), "content": "x = 1\n"}}


def hook(event, payload):
    out = io.StringIO()
    assert run(event, hooks.HANDLERS[event], payload, out) == 0
    return json.loads(out.getvalue()) if out.getvalue() else {}


def denied(out):
    return out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"


def sql(cfg, *statements):
    db = sqlite3.connect(cfg.index_path)
    with db:
        for s in statements:
            db.execute(s)
    db.close()


def garble(cfg):
    for p in cfg.data_dir.glob("index.db-*"):
        p.unlink()
    cfg.index_path.write_bytes(b"garbage" * 2000)


def truncate(cfg):
    sql(cfg, "PRAGMA user_version=1")
    raw = cfg.index_path.read_bytes()
    cfg.index_path.write_bytes(raw[:len(raw) // 2])


def bad_row(cfg):
    sql(cfg, "UPDATE entries SET json='{bad'")


def config(text):
    return lambda cfg: (cfg.data_dir / "config.json").write_text(text)


FAULTS = {"garbage index": garble, "truncated index": truncate, "unreadable row": bad_row,
          "wrong type": config('{"gate": {"history_max": "sixty"}}'), "null": config('{"gate": {"deny_budget": null}}'),
          "section not an object": config('{"gate": true}'), "invalid JSON": config('{"gate": {"history_max": 5,}}')}


@pytest.mark.parametrize("fault", FAULTS.values(), ids=FAULTS.keys())
def test_the_rule_still_holds_and_the_user_hears_once(ruled, fault):
    assert not hook("pre_tool_use", write(ruled, path="ok.py")).get("systemMessage")
    fault(ruled)
    first, second = hook("pre_tool_use", write(ruled)), hook("pre_tool_use", write(ruled))
    assert denied(first) and denied(second)
    assert first["systemMessage"].startswith("Epistemic monitor: ") and "/ledger doctor" in first["systemMessage"]
    assert "systemMessage" not in second
    assert "/ledger doctor" not in first["hookSpecificOutput"]["permissionDecisionReason"]


def test_healthy_monitor_says_nothing(ruled):
    assert "systemMessage" not in hook("session_start", {"session_id": "s1", "cwd": str(ruled.cwd), "source": "startup"})
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "systemMessage" not in out


def test_a_bad_setting_falls_back_to_the_layer_below_and_keeps_the_rest(ruled):
    (ruled.cwd / ".claude").mkdir()
    (ruled.cwd / ".claude" / "epistemic.json").write_text('{"gate": {"enforce": false, "deny_budget": 9}}')
    config('{"gate": {"deny_budget": "many", "tau_by_type": {"constraint": "x", "premise": 0.5}}}')(ruled)
    c = load_config(ruled.cwd)
    assert c.get("gate", "enforce") is False and c.get("gate", "deny_budget") == 9
    assert c.get("gate", "tau_by_type") == {"process": 0.6, "commitment": 0.6, "premise": 0.5}
    assert len(c.problems) == 2 and not any("many" in p for p in c.problems)
    assert not denied(hook("pre_tool_use", write(ruled)))   # the user's enforce=false is not overridden


@pytest.mark.parametrize("value,want", [('"60"', 60), ("0.5", 0.5), ('"0.5"', 0.5)])
def test_numbers_written_as_text_still_work(ruled, value, want):
    config('{"gate": {"deny_budget": %s}}' % value)(ruled)
    c = load_config(ruled.cwd)
    assert c.get("gate", "deny_budget") == want and not c.problems


def test_env_mistake_falls_back_to_the_file(ruled, monkeypatch):
    config('{"gate": {"deny_budget": 7}}')(ruled)
    monkeypatch.setenv("EPISTEMIC_GATE_DENY_BUDGET", "lots")
    monkeypatch.setenv("EPISTEMIC_ADVISOR_MODEL", "5")
    c = load_config(ruled.cwd)
    assert c.get("gate", "deny_budget") == 7 and c.get("advisor", "model") == "5" and len(c.problems) == 1


def test_a_locked_index_costs_one_wait_and_not_the_deny(ruled):
    hook("pre_tool_use", write(ruled, path="ok.py"))
    db = sqlite3.connect(ruled.index_path, isolation_level=None)
    db.execute("BEGIN IMMEDIATE")
    t0 = time.monotonic()
    try:
        out = hook("pre_tool_use", write(ruled))
    finally:
        db.close()
    assert denied(out) and "cannot be written" in out["systemMessage"]
    assert time.monotonic() - t0 < 9   # one 5 s lock timeout, not one per write
    assert not list(ruled.data_dir.glob("*.corrupt"))


def test_an_unwritable_log_does_not_lose_the_deny(ruled):
    ruled.interventions_path.unlink(missing_ok=True)
    ruled.interventions_path.mkdir()
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "log cannot be written" in out["systemMessage"]


def test_repair_keeps_the_damaged_file_and_counts_bad_lines(ruled):
    with open(ruled.ledger_path, "ab") as fh:
        fh.write(b'[]\n{"event": "entry_add", "entry": {"id": "C-0009"}}\n{"event": "superse')
    garble(ruled)
    out = hook("session_start", {"session_id": "s1", "cwd": str(ruled.cwd), "source": "startup"})
    assert "3 unreadable line(s)" in out["systemMessage"] and "src/legacy" in out["hookSpecificOutput"]["additionalContext"]
    assert next(ruled.data_dir.glob("index.db.corrupt-*")).read_bytes().startswith(b"garbage")


def test_a_revoked_rule_stays_revoked_after_a_repair(ruled):
    s = LedgerStore(ruled)
    s.supersede("C-0001", None, "done", by="user")
    s.close()
    garble(ruled)
    assert not denied(hook("pre_tool_use", write(ruled)))


def test_repair_by_a_background_worker_is_reported_by_the_next_hook(ruled):
    garble(ruled)
    LedgerStore(ruled).close()
    assert "rebuilt" in hook("pre_tool_use", write(ruled))["systemMessage"]
    assert "systemMessage" not in hook("pre_tool_use", write(ruled, sid="s2"))


def add(cfg, n, **kw):
    s = LedgerStore(cfg)
    for i in range(n):
        make_entry(s, statement=f"Use library number {i}.", **kw)
    s.close()


def page_of(cfg, name):
    db = sqlite3.connect(cfg.index_path)
    size = db.execute("PRAGMA page_size").fetchone()[0]
    root = db.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (name,)).fetchone()[0]
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    return (root - 1) * size, size


def smash(cfg, name):
    at, size = page_of(cfg, name)
    with open(cfg.index_path, "r+b") as fh:
        fh.seek(at)
        fh.write(b"\xff" * size)


@pytest.mark.parametrize("name", ["session_state", "sqlite_autoindex_session_state_1", "sqlite_autoindex_entries_1", "entries"])
def test_damage_to_any_table_is_repaired(ruled, name):
    hook("pre_tool_use", write(ruled, path="ok.py"))
    smash(ruled, name)
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "rebuilt" in out["systemMessage"]


def test_state_that_is_not_json_reads_as_unset(ruled):
    hook("pre_tool_use", write(ruled, path="ok.py"))
    sql(ruled, "UPDATE session_state SET value='{bad'")
    assert denied(hook("pre_tool_use", write(ruled)))


def test_text_that_is_not_utf8_is_repaired(ruled):
    sql(ruled, "UPDATE entries SET json=CAST(X'7BFF' AS TEXT)")
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "C-0001" in out["systemMessage"]


@pytest.mark.parametrize("ledger", [None, b""], ids=["missing", "empty"])
def test_good_rows_are_not_wiped_when_the_log_cannot_replace_them(ruled, ledger):
    add(ruled, 1)
    sql(ruled, "UPDATE entries SET json='{bad' WHERE id='D-0001'")
    ruled.ledger_path.unlink() if ledger is None else ruled.ledger_path.write_bytes(ledger)
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "no longer enforced: D-0001" in out["systemMessage"]
    add(ruled, 1)   # does not reuse the id of the row that was set aside
    db = sqlite3.connect(ruled.index_path)
    assert db.execute("SELECT count(*) FROM entries").fetchone()[0] == 3
    db.close()


def test_entries_only_the_damaged_file_holds_are_carried_over(ruled):
    ruled.ledger_path.write_bytes(b"")
    hook("pre_tool_use", write(ruled, path="ok.py"))
    smash(ruled, "session_state")
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "1 of them found only in the damaged file" in out["systemMessage"]


@pytest.mark.parametrize("how", ["no log", "cannot write"])
def test_an_index_that_cannot_be_rebuilt_is_used_as_far_as_it_reads(ruled, how):
    hook("pre_tool_use", write(ruled, path="ok.py"))
    smash(ruled, "counters")
    if how == "no log":
        ruled.ledger_path.unlink()
    else:
        (ruled.data_dir / "index.db.rebuild").mkdir()
    out = hook("pre_tool_use", write(ruled))
    assert denied(out) and "could not be rebuilt" in out["systemMessage"]


@pytest.mark.parametrize("line", ["entry_add", "status"])
def test_file_repair_does_not_revive_a_retired_rule(ruled, line):
    s = LedgerStore(ruled)
    s.retire("C-0001", "done", by="user")
    s.close()
    raw = ruled.ledger_path.read_text().splitlines()
    ruled.ledger_path.write_text("\n".join(x[:30] if f'"event": "{line}"' in x else x for x in raw) + "\n")
    if line == "entry_add":   # an index older than the log
        sql(ruled, "UPDATE entries SET status='active', json=replace(json, '\"retired\"', '\"active\"')")
    smash(ruled, "counters")
    out = hook("pre_tool_use", write(ruled))
    assert not denied(out) and "rebuilt" in out["systemMessage"]


def test_a_held_lock_does_not_outlast_the_hook(ruled):
    hook("pre_tool_use", write(ruled, path="ok.py"))
    smash(ruled, "counters")
    t0 = time.monotonic()
    with open(ruled.data_dir / "heal.lock", "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        out = hook("pre_tool_use", write(ruled))
    assert denied(out) and time.monotonic() - t0 < 5


def test_two_processes_handed_the_same_id_keep_both_rules(ruled):
    a, b = LedgerStore(ruled), LedgerStore(ruled)
    first, second = (Entry(id="C-0002", type="constraint", statement=x) for x in ("Never edit a.py.", "Never edit b.py."))
    a.add_entry(first)
    b.add_entry(second)
    assert first.id == "C-0002" and second.id == "C-0003" and len(a.active_entries()) == 3
    a.close()
    b.close()


def test_a_malformed_event_or_id_does_not_stop_the_repair(ruled):
    with open(ruled.ledger_path, "a") as fh:
        fh.write('{"event": "entry_add", "entry": {"id": "D-0009", "type": "decision", "statement": ["a"]}}\n')
    sql(ruled, "UPDATE entries SET id=X'FF00', json='{bad'")
    assert denied(hook("pre_tool_use", write(ruled)))
    garble(ruled)
    assert denied(hook("pre_tool_use", write(ruled)))


def test_row_repair_touches_only_the_bad_row(ruled):
    add(ruled, 2)
    s = LedgerStore(ruled)
    s.set_embedding("D-0001", [1.0, 0.0])
    s.retire("D-0002", "done", by="user")
    s.close()
    raw = ruled.ledger_path.read_bytes().splitlines(keepends=True)
    ruled.ledger_path.write_bytes(b"".join(raw[:-1]) + raw[-1][:20] + b"\n")   # the retirement is no longer readable
    sql(ruled, "UPDATE entries SET json='{bad' WHERE id='C-0001'")
    assert denied(hook("pre_tool_use", write(ruled)))
    s = LedgerStore(ruled)
    assert s.get_entry("D-0002").status == "retired" and s.search_vector([1.0, 0.0])
    s.close()


def test_an_interrupted_rebuild_leaves_nothing_half_done(ruled, monkeypatch):
    add(ruled, 20)
    s = LedgerStore(ruled)
    real, calls = LedgerStore._upsert, []

    def dies(self, *a, **k):
        calls.append(1)
        if len(calls) > 5:
            raise KeyboardInterrupt
        return real(self, *a, **k)
    monkeypatch.setattr(LedgerStore, "_upsert", dies)
    with pytest.raises(KeyboardInterrupt):
        s.rebuild_from_events()
    s.close()
    monkeypatch.setattr(LedgerStore, "_upsert", real)
    s = LedgerStore(ruled)
    assert s.count_entries() == 21
    s.close()


def test_a_rule_recorded_by_a_process_that_was_open_during_the_repair_is_kept(ruled):
    worker = LedgerStore(ruled)
    smash(ruled, "session_state")
    LedgerStore(ruled).close()
    make_entry(worker, type="constraint", statement="Never edit b.py.", falsifiers=[{"kind": "path_glob_forbidden", "glob": "b.py"}])
    worker.close()
    assert denied(hook("pre_tool_use", write(ruled, path="b.py")))


def test_null_still_means_off(ruled, monkeypatch):
    config('{"gate": {"enforce": null}, "advisor": {"provider": null}}')(ruled)
    monkeypatch.setenv("EPISTEMIC_EMBEDDINGS_PROVIDER", "false")
    monkeypatch.delenv("EPISTEMIC_ADVISOR_PROVIDER")
    c = load_config(ruled.cwd)
    assert c.get("gate", "enforce") is False and not c.problems
    assert c.get("advisor", "provider") == c.get("embeddings", "provider") == "none"


def test_an_odd_repair_notice_does_not_cost_the_deny(ruled):
    ruled.repair_notice_path.write_bytes(b"\xff\n")
    assert denied(hook("pre_tool_use", write(ruled)))


def test_a_lone_surrogate_in_the_content_does_not_skip_the_gate(ruled):
    p = write(ruled)
    p["tool_input"]["content"] = "\ud800"
    assert denied(hook("pre_tool_use", p))


@pytest.mark.parametrize("f", [{"kind": "diff_regex_forbidden", "pattern": None}, "text",
                               {"kind": "command_requires_prior", "pattern": "x", "prior_pattern": 3, "window": "w"}])
def test_one_malformed_falsifier_does_not_switch_the_gate_off(ruled, f):
    s = LedgerStore(ruled)
    make_entry(s, statement="Use PostgreSQL.", falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "a"}])
    s.close()
    db = sqlite3.connect(ruled.index_path)
    d = json.loads(db.execute("SELECT json FROM entries WHERE id='D-0001'").fetchone()[0])
    d["falsifiers"] = [f]
    with db:
        db.execute("UPDATE entries SET json=? WHERE id='D-0001'", (json.dumps(d),))
    db.close()
    assert denied(hook("pre_tool_use", write(ruled)))


def test_a_crash_in_the_gate_is_reported_once_per_session(ruled, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bug")
    monkeypatch.setattr(hooks, "_pre_tool_use", boom)
    assert "was not checked against your rules (RuntimeError: bug)" in hook("pre_tool_use", write(ruled))["systemMessage"]
    assert hook("pre_tool_use", write(ruled)) == {}
    assert "systemMessage" in hook("pre_tool_use", write(ruled, sid="s2"))


def _spawn(root, cfg, event="pre_tool_use", sid="s1"):
    p = subprocess.Popen([sys.executable, "-I", str(root / "bin" / "em-hook"), "hook", event], text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ))
    p.stdin.write(json.dumps(write(cfg, sid=sid)))
    p.stdin.close()
    return p


def test_concurrent_hooks_repair_once_and_all_deny(ruled):
    garble(ruled)
    procs = [_spawn(ROOT, ruled, sid=f"s{i}") for i in range(8)]
    outs = [json.loads(p.stdout.read() or "{}") for p in procs]
    for p in procs:
        p.wait()
        p.stdout.close()
        p.stderr.close()
    assert all(denied(o) for o in outs)
    assert sum("rebuilt" in o.get("systemMessage", "") for o in outs) == 1


def test_a_plugin_that_cannot_load_says_so(ruled, tmp_path, monkeypatch):
    (tmp_path / "tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    broken = tmp_path / "plugin"
    shutil.copytree(ROOT / "bin", broken / "bin")
    shutil.copytree(ROOT / "src", broken / "src", ignore=shutil.ignore_patterns("__pycache__"))
    with open(broken / "src/epistemic_monitor/hooks.py", "a") as fh:
        fh.write("\nfrom .gate import _gone\n")
    for event, heard in (("stop", False), ("pre_tool_use", True), ("session_start", False), ("pre_tool_use", False)):
        p = _spawn(broken, ruled, event)
        out, err = p.stdout.read(), p.stderr.read()
        p.stdout.close()
        p.stderr.close()
        assert p.wait() == 0 and "_gone" in err
        assert ("cannot start" in out) is heard


def test_doctor_reports_without_repairing(ruled, monkeypatch):
    from epistemic_monitor.doctor import run_checks
    config('{"gate": true}')(ruled)
    assert {c["name"]: c["ok"] for c in run_checks(ruled)}["index"] is True
    garble(ruled)
    got = {c["name"]: c["ok"] for c in run_checks(load_config(ruled.cwd))}
    assert got["index"] is False and got["config"] is False and got["ledger"] is True
    assert ruled.index_path.read_bytes().startswith(b"garbage")
