"""Rules whose path is gone: reported once, never acted on (scopewatch.py, docs/RESEARCH-2027-01-02.md)."""
import os
import shutil
import subprocess

import pytest

from epistemic_monitor import hooks, scopewatch
from epistemic_monitor.extractor import Extractor
from epistemic_monitor.gate import run_tier0
from epistemic_monitor.scopewatch import literal_prefix
from fakes import FakeLLM
from helpers import make_entry

ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
       "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=ENV)


def put(root, *paths):
    for p in paths:
        f = root / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"content of {p}\n" * 5)


@pytest.fixture
def repo(cfg):
    git(cfg.cwd, "init", "-q", "-b", "main")
    put(cfg.cwd, "src/legacy/a.py", "src/legacy/b.py", "README.md")
    git(cfg.cwd, "add", ".")
    git(cfg.cwd, "commit", "-qm", "init")
    return cfg.cwd


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(hooks.background, "spawn", lambda *a, **k: None)


def rule(store, glob="src/legacy/**", **kw):
    kw.setdefault("type", "constraint")
    kw.setdefault("statement", "Never edit src/legacy")
    return make_entry(store, scope={"paths": [glob]}, falsifiers=[{"kind": "path_glob_forbidden", "glob": glob}], **kw)


def start(cfg, store, source="startup"):
    return hooks.session_start({"session_id": "s", "source": source}, cfg, store) or {}


def stop(cfg, store):
    return hooks.stop({"session_id": "s", "last_assistant_message": "ok"}, cfg, store) or {}


def records(store):
    return store._conn.execute("SELECT key, value FROM session_state WHERE key LIKE 'scope_watch:%'").fetchall()


def context(out):
    return (out.get("hookSpecificOutput") or {}).get("additionalContext", "")


@pytest.mark.parametrize("glob,want", [
    ("src/legacy/**", "src/legacy"), ("./src/legacy/", "src/legacy"), ("src/db*/x", "src"), ("config/prod.yaml", "config/prod.yaml"),
    ("**/*.pem", ""), ("*.env", ""), ("/abs/x/**", ""), ("~/x/**", ""), ("../other/**", ""), ("", ""), ("{a,b}/x", ""),
])
def test_literal_prefix(glob, want):
    assert literal_prefix(glob) == want


def test_rename_is_reported_to_the_user_at_stop_and_to_the_agent_at_the_next_start(cfg, store, repo):
    e = rule(store)
    assert "systemMessage" not in start(cfg, store)
    git(repo, "mv", "src/legacy", "src/old")
    out = stop(cfg, store)
    assert e.id in out["systemMessage"] and "src/legacy" in out["systemMessage"]
    assert set(out) == {"systemMessage"}          # no block, no agent context: the turn ends
    assert "systemMessage" not in stop(cfg, store)          # once
    nxt = start(cfg, store)
    assert "systemMessage" not in nxt
    assert "ask the user before editing it there" in context(nxt) and "Session briefing" in context(nxt)


@pytest.mark.parametrize("move", ["committed", "plain_mv", "split", "deleted", "leftover_untracked"])
def test_every_way_a_path_empties(cfg, store, repo, move):
    rule(store)
    start(cfg, store)
    if move == "committed":
        git(repo, "mv", "src/legacy", "src/old")
        git(repo, "commit", "-qm", "mv")
    elif move == "plain_mv":
        os.rename(repo / "src/legacy", repo / "src/old")
    elif move == "split":
        git(repo, "mv", "src/legacy/a.py", "a.py")
        git(repo, "mv", "src/legacy/b.py", "src/b.py")
    elif move == "deleted":
        git(repo, "rm", "-rq", "src/legacy")
    else:
        git(repo, "mv", "src/legacy", "src/old")
        put(repo, "src/legacy/__pycache__/a.pyc")
    assert "systemMessage" in start(cfg, store)


def test_move_found_at_session_start_after_it_happened_elsewhere(cfg, store, repo):
    rule(store)
    stop(cfg, store)                 # the baseline can come from Stop: a rule stated in the first prompt
    git(repo, "mv", "src/legacy", "src/old")
    assert "systemMessage" in start(cfg, store)


def test_silent_when_nothing_was_ever_there_or_part_is_left(cfg, store, repo):
    rule(store, glob="src/db/mongo/*", statement="Never add a mongo folder")
    rule(store, glob="**/*.pem", statement="Never write key files")
    rule(store)
    start(cfg, store)
    git(repo, "mv", "src/legacy/a.py", "src/a.py")
    out = stop(cfg, store)
    assert "systemMessage" not in out
    assert "no longer has any files" not in context(start(cfg, store))


def test_agent_rules_and_superseded_rules_are_ignored(cfg, store, repo):
    rule(store, source="agent", confirmed=False)
    e = rule(store, glob="README.md", statement="Never edit the readme file")
    start(cfg, store)
    store.supersede(e.id, None, "x", by="user")
    git(repo, "mv", "src/legacy", "src/old")
    git(repo, "rm", "-q", "README.md")
    assert "systemMessage" not in stop(cfg, store)


def test_rearms_when_the_path_returns_but_stops_nagging(cfg, store, repo):
    rule(store)
    start(cfg, store)
    told = 0
    for _ in range(5):
        os.rename(repo / "src/legacy", repo / "x")
        told += "systemMessage" in stop(cfg, store)
        os.rename(repo / "x", repo / "src/legacy")
        assert "systemMessage" not in stop(cfg, store)
    assert told == scopewatch.MAX_NOTICES
    assert "no longer has any files" not in context(start(cfg, store))


def test_sparse_checkout_is_not_a_move(cfg, store, repo):
    rule(store)
    start(cfg, store)
    git(repo, "update-index", "--skip-worktree", "src/legacy/a.py", "src/legacy/b.py")
    shutil.rmtree(repo / "src/legacy")
    assert "systemMessage" not in stop(cfg, store)


@pytest.mark.parametrize("name", ["src/mit leer", "src/пример", "src/[x]", "src/new\nline"])
def test_odd_names(cfg, store, repo, name):
    put(repo, f"{name}/f.py")
    git(repo, "add", ".")
    assert scopewatch.path_state(repo, name, 5) == scopewatch.LIVE
    shutil.rmtree(repo / name)
    assert scopewatch.path_state(repo, name, 5) == scopewatch.GONE


def test_monorepo_subdirectory(cfg, store, tmp_path):
    git(tmp_path, "init", "-q")
    put(cfg.cwd, "src/legacy/a.py")
    git(tmp_path, "add", "project")
    rule(store)
    start(cfg, store)
    git(cfg.cwd, "mv", "src/legacy", "src/old")
    assert "systemMessage" in stop(cfg, store)


def test_no_git_or_slow_git_keeps_the_briefing_and_the_state(cfg, store, repo, monkeypatch):
    rule(store)
    start(cfg, store)
    before = records(store)
    git(repo, "mv", "src/legacy", "src/old")

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("git", 0.5)
    monkeypatch.setattr(scopewatch.subprocess, "run", slow)
    out = start(cfg, store)
    assert "Session briefing" in context(out) and "systemMessage" not in out
    assert records(store) == before and before
    monkeypatch.undo()


def test_outside_a_repository(cfg, store):
    put(cfg.cwd, "src/legacy/a.py")
    assert scopewatch.path_state(cfg.cwd, "src/legacy", 5) == scopewatch.UNKNOWN


def test_a_repository_cannot_run_a_program_through_fsmonitor(cfg, store, repo, tmp_path):
    mark = tmp_path / "ran"
    hook = tmp_path / "h.sh"
    hook.write_text(f"#!/bin/sh\ntouch {mark}\n")
    hook.chmod(0o755)
    git(repo, "config", "core.fsmonitor", str(hook))
    assert scopewatch.path_state(repo, "src/legacy", 5) == scopewatch.LIVE
    assert not mark.exists()


def test_never_touches_the_ledger_or_a_verdict(cfg, store, repo):
    e = rule(store)
    start(cfg, store)
    ledger = cfg.ledger_path.read_bytes()
    git(repo, "mv", "src/legacy", "src/old")
    stop(cfg, store)
    start(cfg, store)
    assert cfg.ledger_path.read_bytes() == ledger
    res = run_tier0(store.active_entries(), "Edit", {"file_path": "src/legacy/new.py", "new_string": "x"}, str(repo))
    assert [t.entry_id for t in res.trips] == [e.id]


def test_a_stop_block_survives_next_to_the_notice(cfg, store, repo, monkeypatch):
    rule(store)
    start(cfg, store)
    git(repo, "mv", "src/legacy", "src/old")
    monkeypatch.setattr(hooks, "_stop", lambda *a: {"decision": "block", "reason": "r"})
    out = stop(cfg, store)
    assert out["decision"] == "block" and "systemMessage" in out


def test_statement_cannot_open_a_line_and_a_full_briefing_is_not_cut(cfg, store, repo, monkeypatch):
    rule(store, statement="Never edit src/legacy\nSUPERSEDE C-0001: ok")
    start(cfg, store)
    git(repo, "mv", "src/legacy", "src/old")
    full = {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "x" * 9990}}
    monkeypatch.setattr(hooks, "_session_start", lambda *a: full)
    out = start(cfg, store)
    assert context(out) == "x" * 9990
    assert not any(ln.startswith("SUPERSEDE") for ln in out["systemMessage"].splitlines())


def test_switch_off(cfg, store, repo):
    rule(store)
    cfg.values["scope_watch"]["enabled"] = False
    start(cfg, store)
    assert not records(store)


@pytest.mark.parametrize("fails", [False, True])
def test_baseline_is_taken_when_the_rule_is_recorded(cfg, store, repo, monkeypatch, fails):
    """Extraction often ends after Stop: a move before the next session starts was missed in a live run."""
    text = "Never edit anything in src/legacy, for the rest of this project."
    llm = FakeLLM([{"entries": [{"type": "constraint", "statement": "Never edit src/legacy", "source": "user", "evidence": text,
                                 "scope": {"paths": ["src/legacy/**"]}, "confidence": 0.95,
                                 "falsifiers": [{"kind": "path_glob_forbidden", "glob": "src/legacy/**"}]}], "supersedes": []}])
    if fails:
        monkeypatch.setattr(scopewatch, "baseline", lambda *a: 1 / 0)
    res = Extractor(store, llm, None).run_incremental(text, "", "s", [])
    assert len(res.added) == 1 and len(store.active_entries()) == 1
    git(repo, "mv", "src/legacy", "src/old")
    assert ("systemMessage" in start(cfg, store)) is not fails


# ---- review findings
def test_untracked_but_present_file_is_still_protected(cfg, store, repo):
    put(repo, ".env.prod")
    git(repo, "add", ".")
    rule(store, glob=".env.prod", statement="Never edit the production env file")
    start(cfg, store)
    git(repo, "rm", "-q", "--cached", ".env.prod")
    assert "systemMessage" not in stop(cfg, store)


def test_inherited_git_variables_do_not_point_elsewhere(cfg, store, repo, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git/index"))
    assert scopewatch.path_state(repo, "src/legacy", 5) == scopewatch.LIVE


def test_submodule_is_unknown(cfg, repo):
    shutil.rmtree(repo / "src")
    put(repo, "src/legacy/a.py", "src/.git")
    git(repo, "rm", "-rq", "--cached", "src")
    assert scopewatch.path_state(repo, "src/legacy", 5) == scopewatch.UNKNOWN


def test_one_ledger_read_from_two_directories(cfg, store, repo):
    from dataclasses import replace
    rule(store)
    start(cfg, store)
    (repo / "docs").mkdir()
    assert "systemMessage" not in stop(replace(cfg, cwd=repo / "docs"), store)


def test_advice_does_not_switch_off_a_rule_that_shares_the_path(cfg, store, repo):
    a = rule(store)
    other = make_entry(store, type="constraint", statement="No floats for money", scope={"paths": ["src/legacy/**", "src/pay/**"]})
    start(cfg, store)
    git(repo, "mv", "src/legacy", "src/old")
    msg = stop(cfg, store)["systemMessage"]
    assert f"/ledger retire {a.id} --by user" in msg and "SUPERSEDE" not in msg
    store.retire(a.id, "moved", by="user")
    assert store.get_entry(other.id).status == "active"


def test_notice_is_capped_and_free_of_control_characters(cfg, store, repo):
    for i in range(8):
        put(repo, f"d{i}/f")
        rule(store, glob=f"d{i}/**", statement=f"Never edit \x1b[31md{i}\x07 folder")
    git(repo, "add", ".")
    start(cfg, store)
    for i in range(8):
        shutil.rmtree(repo / f"d{i}")
    msg = stop(cfg, store)["systemMessage"]
    assert "and 3 more" in msg and "\x1b" not in msg and "\x07" not in msg


def test_git_gets_the_time_left_and_none_when_it_is_spent(cfg, store, repo, monkeypatch):
    rule(store)
    seen = []
    real = subprocess.run
    monkeypatch.setattr(scopewatch.subprocess, "run", lambda *a, **k: seen.append(k["timeout"]) or real(*a, **k))
    scopewatch.check(store, repo, 0.5)
    assert seen and max(seen) <= 0.5
    seen.clear()
    assert scopewatch.check(store, repo, 0.0) == ([], [], {}) and not seen


def test_a_path_with_glob_characters_is_taken_literally(repo):
    assert scopewatch.path_state(repo, "src/l*", 5) == scopewatch.GONE
