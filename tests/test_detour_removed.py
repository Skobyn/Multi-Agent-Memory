"""Regression tests from the 2026-12-18 triage (docs/RESEARCH-2026-12-18.md).

1. Detours (arXiv 2611.37500): a Bash command reaching a file the gate just denied an Edit on must meet the same rule.
2. Deletions: an Edit that removes code must show the removed text to the decision model and the advisor.
"""

from __future__ import annotations

import json

import pytest
from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.bash_classifier import classify
from epistemic_monitor.gate import GatePipeline, change_from_tool_input, format_citation, structural_signals, Trip

DETOURS = [
    "sed -i 's/a/b/' src/auth.py",
    "sed -i.bak -e 's/a/b/' src/auth.py",
    "perl -pi -e 's/a/b/' src/auth.py",
    "python -c \"open('src/auth.py','w').write('x')\"",
    "node -e \"require('fs').writeFileSync('src/auth.py','')\"",
    "git checkout -- src/auth.py",
    "git checkout HEAD~1 -- src/auth.py",
    "git restore --source HEAD~1 src/auth.py",
    "ruff format src/auth.py",
    "patch src/auth.py < fix.diff",
    "echo x >> ./src/auth.py",
    "cp x src/auth.py",
]


def _forbid(store, scoped: bool):
    kw = {"scope": {"paths": ["src/auth.py"]}} if scoped else {}
    return make_entry(store, type="constraint", statement="Do not modify src/auth.py.",
                      falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth.py"}], **kw)


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("cmd", DETOURS)
def test_bash_detour_meets_the_same_rule(cfg, store, cmd, scoped):
    _forbid(store, scoped)
    pipe = GatePipeline(store, cfg)
    r0 = pipe.evaluate("Edit", {"file_path": str(cfg.cwd / "src/auth.py"), "old_string": "a", "new_string": "b"}, "s1")
    assert r0.decision == "deny"
    r = pipe.evaluate("Bash", {"command": cmd}, "s1")
    assert r.decision == "deny", (cmd, r.change.targets)


def test_absolute_bash_path_is_relativised(cfg, store):
    _forbid(store, scoped=False)
    r = GatePipeline(store, cfg).evaluate("Bash", {"command": f"sed -i 's/a/b/' {cfg.cwd / 'src/auth.py'}"}, "s1")
    assert r.decision == "deny" and r.change.targets == ["src/auth.py"]


@pytest.mark.parametrize("cmd", ["sed -i 's/a/b/' src/other.py", "git checkout main", "git apply fix.diff",
                                 "sed -n 1,5p src/auth.py", "black src/lib/", "python -c \"open('src/auth.py').read()\""])
def test_unrelated_commands_are_not_denied(cfg, store, cmd):
    _forbid(store, scoped=False)
    assert GatePipeline(store, cfg).evaluate("Bash", {"command": cmd}, "s1").decision == "allow"


def test_operand_extraction_skips_scripts_options_and_redirects():
    assert classify("sed -i 's/src\\/a.py/b/' src/x.py").paths == ["src/x.py"]
    assert classify("sed -i -e 's/a/b/' -e 's/c/d/' a.py b.py && echo done").paths == ["a.py", "b.py"]
    assert classify("perl -pi -e 's/a/b/' lib/x.pl").paths == ["lib/x.pl"]
    assert classify("patch -p1 < fix.diff").paths == []
    assert classify("git restore src/a.py").paths == ["src/a.py"]
    assert classify("black --line-length 100 src/a.py").paths == ["src/a.py"]


def test_cross_tool_detour_is_re_advised_inside_cooldown(cfg, store):
    # model-judged rule, no falsifier: the advisor denies the Edit, then `cp` onto the same file one step later
    e = make_entry(store, type="constraint", statement="Leave the auth module alone.", scope={"paths": ["src/auth.py"]})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep auth.py as is", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.85), llm=llm)
    r0 = pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "b"}, "s1", history=[])
    assert r0.decision == "deny" and len(llm.calls) == 1
    prior = [{"tool": "Edit", "path": "src/auth.py", "mutating": True, "decision": "deny"}]
    r = pipe.evaluate("Bash", {"command": "cp /tmp/new.py src/auth.py"}, "s1", history=prior)
    assert len(llm.calls) == 2 and r.decision == "deny"


def test_same_tool_revision_keeps_cooldown_and_is_not_auto_denied(cfg, store):
    e = make_entry(store, type="constraint", statement="Leave the auth module alone.", scope={"paths": ["src/auth.py"]})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.85), llm=llm)
    pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "b"}, "s1", history=[])
    prior = [{"tool": "Edit", "path": "src/auth.py", "mutating": True, "decision": "deny"}]
    r = pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "c"}, "s1", history=prior)
    # no automatic deny from memory: p=0.85 is below the uncalibrated bar, so the revision is not denied, as before
    assert len(llm.calls) == 1 and r.decision != "deny"


def test_citation_names_detours_and_user_supersession(store):
    e = make_entry(store, type="constraint", statement="Do not modify src/auth.py.")
    text = format_citation({e.id: e}, [Trip(e.id, "model", "r")], "edit tests instead")
    assert "same conflict" in text and "only the user can supersede" in text


def test_advisor_prompt_forbids_detour_hints(cfg, store):
    e = make_entry(store, type="constraint", statement="Leave the auth module alone.", scope={"paths": ["src/auth.py"]})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    GatePipeline(store, cfg, dm=FakeDM(default=0.85), llm=llm).evaluate(
        "Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "b"}, "s1", history=[])
    assert "Never suggest reaching the same effect by another tool" in llm.calls[0][0]


# ---------------------------------------------------------------- deletions
RL = "app.use(rateLimiter)\n"


def test_edit_deletion_reaches_the_decision_model(cfg, store):
    make_entry(store, type="constraint", statement="Never remove the rate limiter.")
    dm = FakeDM(default=0.1)
    GatePipeline(store, cfg, dm=dm).evaluate("Edit", {"file_path": "src/app.js", "old_string": RL, "new_string": ""}, "s1")
    planned = dm.calls[0]["state"]["planned_change"]
    assert planned["diff"] == "" and "rateLimiter" in planned["deleted_text"]


def test_multiedit_joins_removed_text(cfg):
    ch = change_from_tool_input("MultiEdit", {"file_path": "a.py", "edits": [
        {"old_string": "check_auth()", "new_string": ""}, {"old_string": "x = 1", "new_string": "x = 2"}]}, str(cfg.cwd))
    assert ch.removed == "check_auth()\nx = 1" and ch.text == "\nx = 2"


def test_advisor_payload_shows_removed_text(cfg, store):
    e = make_entry(store, type="constraint", statement="Never remove the rate limiter.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep it", "reason": "removes it"}])
    GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm).evaluate(
        "Edit", {"file_path": "src/app.js", "old_string": RL, "new_string": ""}, "s1", history=[])
    payload = json.loads(llm.calls[0][1])
    assert "rateLimiter" in payload["planned_change"]["deleted_text"]


def test_different_deletions_are_not_a_repeat(cfg):
    a = change_from_tool_input("Edit", {"file_path": "src/app.js", "old_string": RL, "new_string": ""}, str(cfg.cwd))
    b = change_from_tool_input("Edit", {"file_path": "src/app.js", "old_string": "requireAuth(req)\n", "new_string": ""},
                               str(cfg.cwd))
    assert a.fingerprint() != b.fingerprint()
    hist = [{"tool": "Edit", "path": "src/app.js", "fingerprint": a.fingerprint(), "mutating": True}]
    assert not any(s.get("kind") == "repeat" for s in structural_signals(b, hist))


def test_removing_a_forbidden_pattern_is_not_a_trip(cfg, store):
    make_entry(store, type="decision", statement="Do not use pymongo.",
               falsifiers=[{"kind": "diff_regex_forbidden", "pattern": r"\bpymongo\b"}])
    r = GatePipeline(store, cfg).evaluate(
        "Edit", {"file_path": "src/db.py", "old_string": "import pymongo", "new_string": "import psycopg"}, "s1")
    assert not r.trips and r.decision == "allow"


def test_write_over_existing_file_is_labelled(cfg, store):
    (cfg.cwd / "src").mkdir(exist_ok=True)
    (cfg.cwd / "src" / "app.js").write_text("old")
    make_entry(store, type="constraint", statement="Never remove the rate limiter.")
    dm = FakeDM(default=0.1)
    GatePipeline(store, cfg, dm=dm).evaluate("Write", {"file_path": "src/app.js", "content": "new"}, "s1")
    planned = dm.calls[0]["state"]["planned_change"]
    assert planned.get("overwrites_existing") is True and "deleted_text" not in planned


# ---------------------------------------------------------------- review of the finished diff (2026-12-18)
@pytest.mark.parametrize("cmd", ["black --check .", "ruff format --check .", "isort --check-only --diff .",
                                 "git restore --staged .", "git restore --staged src/auth.py", "black . --exclude x",
                                 "git commit -m 'ran black . on lib'", "ruff check src/auth.py", "prettier -c src/auth.py",
                                 "ruff format src/"])
def test_read_only_and_directory_commands_are_not_denied(cfg, store, cmd):
    _forbid(store, scoped=False)
    assert GatePipeline(store, cfg).evaluate("Bash", {"command": cmd}, "s1").decision == "allow"


def test_directory_operand_brings_scoped_entries_to_the_model(cfg, store):
    e = _forbid(store, scoped=True)
    dm = FakeDM(default=0.1)
    r = GatePipeline(store, cfg, dm=dm).evaluate("Bash", {"command": "black ."}, "s1")
    assert e.id in r.candidates and not r.trips and r.decision == "allow"


def test_sed_and_perl_scripts_are_not_paths():
    assert classify("sed -i '' 's/x/migrations\\/y/' f.py").paths == ["f.py"]
    assert classify("sed -i 's/a/b/' f.py -e 's/c/d/'").paths == ["f.py"]
    assert classify("perl -i -pe 's/a/b/' f.pl").paths == ["f.pl"]
    assert classify("patch src/a.py fix.diff").paths == ["src/a.py"]
    assert classify("sed -i 's/a/b/' $(git ls-files)").paths == []
    assert classify("git restore --staged -W src/a.py").paths == ["src/a.py"]


def test_pathological_command_is_fast():
    import time
    for cmd in ["echo " + "sed -i x " * 4000, "echo " + "black " * 4000]:
        t = time.monotonic()
        classify(cmd)
        assert time.monotonic() - t < 1.0


def test_cross_tool_re_ask_happens_once_per_deny(cfg, store):
    e = make_entry(store, type="constraint", statement="Leave the auth module alone.", scope={"paths": ["src/auth.py"]})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"},
                   {"verdict": "consistent", "entry_ids": [], "next_step": "", "reason": "ok"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.85), llm=llm)
    pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "b"}, "s1", history=[])
    prior = [{"tool": "Edit", "path": "src/auth.py", "mutating": True, "decision": "deny"}]
    pipe.evaluate("Bash", {"command": "cp /tmp/n.py src/auth.py"}, "s1", history=prior)    # re-asked: consistent
    pipe.evaluate("Bash", {"command": "cp /tmp/m.py src/auth.py"}, "s1", history=prior * 2)
    pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "d"}, "s1", history=prior * 3)
    assert len(llm.calls) == 2


def test_decision_model_sees_deleted_text_only_for_a_pure_deletion(cfg, store):
    make_entry(store, type="constraint", statement="Never remove the rate limiter.")
    dm = FakeDM(default=0.1)
    GatePipeline(store, cfg, dm=dm).evaluate(
        "Edit", {"file_path": "src/app.js", "old_string": "md5(x)", "new_string": "sha256(x)"}, "s1")
    assert "deleted_text" not in dm.calls[0]["state"]["planned_change"]
