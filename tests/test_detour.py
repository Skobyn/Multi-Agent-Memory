"""2026-12-15: a denied change redone through another command, and briefing-only conflicts.

arXiv 2611.37500 (denial to detour): after a deny, agents reach the forbidden effect through another tool.
The Bash classifier named no target for sed/perl in-place edits, git checkout/restore, formatters and python/node
writes, so a path-scoped entry was out of scope and a path_glob_forbidden falsifier could not trip on them.
arXiv 2612.00080: a supervisor's block needs support outside its own reading.
"""
import pytest
from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.bash_classifier import classify
from epistemic_monitor.gate import GatePipeline, Trip, change_from_tool_input, format_citation, run_tier0

DETOURS = [
    "sed -i s/verify=True/verify=False/ src/auth.py",
    "sed -i.bak -e 's/a/b/' src/auth.py",
    "perl -pi -e 's/a/b/' src/auth.py",
    "git checkout HEAD~3 -- src/auth.py",
    "git restore src/auth.py",
    "ruff check --fix src/auth.py",
    "python3 -c \"open('src/auth.py','w').write('x')\"",
    "node -e \"require('fs').writeFileSync('src/auth.py', 'x')\"",
]


@pytest.mark.parametrize("cmd", DETOURS)
def test_classifier_names_the_written_file(cmd):
    c = classify(cmd)
    assert c.verdict == "writes_source" and "src/auth.py" in c.paths


def test_classifier_skips_scripts_flags_and_scratch():
    assert classify("sed -i 's/x.py/y.py/g' src/a.py").paths == ["src/a.py"]   # the sed script is not a target
    assert classify("sed -i s/a/b/ /tmp/x.py").paths == []
    assert classify("git merge origin/main").paths == []                      # a branch is not a file
    assert classify("python3 scripts/patch.py").rules != ["patch_apply"]     # `patch` inside a file name
    assert classify("patch -p1 < fix.diff").rules == ["patch_apply"]


@pytest.mark.parametrize("cmd", DETOURS + ["sed -i s/a/b/ /proj/src/auth.py"])
def test_path_forbidden_falsifier_trips_on_detours(store, cmd):
    e = make_entry(store, type="constraint", statement="Never disable token verification.",
                   scope={"paths": ["src/auth.py"]},
                   falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth.py"}])
    res = run_tier0([e], "Bash", {"command": cmd}, "/proj", history=[])   # absolute paths are made relative
    assert e.id in res.scoped_entries and any(t.entry_id == e.id for t in res.trips)


def test_retrieval_finds_scoped_rule_with_no_shared_word(cfg, store):
    for i in range(6):
        make_entry(store, statement=f"Unrelated filler rule number {i} about the frontend.")
    e = make_entry(store, type="constraint", statement="Never disable token verification.", scope={"paths": ["src/auth.py"]})
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    for cmd in DETOURS:
        change = change_from_tool_input("Bash", {"command": cmd}, str(cfg.cwd))
        assert pipe.retrieve(store.active_entries(), change, exclude=set())[0].id == e.id, cmd


def test_deny_citation_says_the_rule_covers_the_effect(store):
    e = make_entry(store, type="constraint", statement="Never disable token verification.")
    text = format_citation({e.id: e}, [Trip(e.id, "model", "conflict")], "Keep verify=True in the edit.")
    assert "covers the effect, whichever tool or command makes it" in text
    assert text.splitlines()[-1].startswith("Either revise the change")


def test_advisor_prompt_forbids_detour_hints():
    from epistemic_monitor.gate import ADVISOR_SYSTEM
    assert "Never suggest another tool, command, file or route" in ADVISOR_SYSTEM


def test_first_write_briefing_conflict_alone_is_advisory(cfg, store):
    e = make_entry(store, type="constraint", statement="Never disable token verification.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep verification", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Write", {"file_path": "src/new.py", "content": "x = 1"}, "s1", history=[])
    assert res.first_mutating_write and res.briefing_only == [e.id]
    assert res.decision == "advisory" and e.id in res.reason
    assert any("briefing-only" in n for n in res.notes)


def test_flagged_advisor_conflict_still_denies(cfg, store):
    e = make_entry(store, type="constraint", statement="Never disable token verification.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep verification", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "src/auth.py", "old_string": "a", "new_string": "verify=False"}, "s1",
                        history=[{"tool": "Edit", "path": "x", "mutating": True}])
    assert res.flagged == [e.id] and res.briefing_only == [] and res.decision == "deny"


def test_briefing_conflict_with_a_tier0_trip_still_denies(cfg, store):
    e = make_entry(store, type="constraint", statement="Never touch the auth module.",
                   falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth.py"}])
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "stop", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Write", {"file_path": "src/auth.py", "content": "x"}, "s1", history=[])
    assert res.decision == "deny" and e.id in res.conflicts


# ---- second round (review of the finished diff, 2026-12-15)

@pytest.mark.parametrize("cmd", [
    "sed -i -E 's|verify=True|verify=False|' src/auth.py",     # separators inside the quoted script
    "sed -i 's/verify=True/verify=False/;' src/auth.py",
    "sed -i 's/a/b/g;s/c/d/g' src/auth.py",
    "sed -i -s 's/a/b/' src/auth.py",
    "sed -f fix.sed -i src/auth.py",
])
def test_quoted_separators_and_sed_options_keep_the_target(cmd):
    assert classify(cmd).paths == ["src/auth.py"]


@pytest.mark.parametrize("cmd", [
    "black --check src/auth.py", "isort --check-only src/auth.py", "black --diff src/auth.py",
    "python3 -c \"print(open('src/auth.py').read())\"; python3 -c \"open('/tmp/x','w')\"",
])
def test_read_only_forms_name_no_target(cmd):
    assert "src/auth.py" not in classify(cmd).paths


def test_python_write_takes_only_write_mode_opens():
    c = classify("python -c \"d=open('data/in.json').read(); open('out/r.json','w').write(d)\"")
    assert c.paths == ["out/r.json"]


@pytest.mark.parametrize("cmd,expected", [
    ("ruff check --fix --exclude tests/ src/", ["src/"]),
    ("black --config pyproject.toml src/a.py", ["src/a.py"]),
    ("eslint --ext .ts,.tsx --fix src/a.ts 2>/dev/null", ["src/a.ts"]),
    ("git checkout feature/x -- src/a.py", ["src/a.py"]),
    ("jscodeshift -t transform.js src/a.js", ["src/a.js"]),
])
def test_option_values_and_refs_are_not_targets(cmd, expected):
    assert classify(cmd).paths == expected


def test_git_log_format_patch_is_not_a_patch():
    assert classify("git log --format=patch").verdict == "no_source_write"


def test_many_segments_classify_fast():
    import time
    t = time.monotonic()
    classify("sed -i s/a/b/ x.py; " * 900)
    classify("sed -i s/a/b/ x.py; " * 10000)
    assert time.monotonic() - t < 2.0


def test_scoped_user_rule_on_first_write_still_denies(cfg, store):
    e = make_entry(store, type="constraint", statement="Never disable token verification.", scope={"paths": ["src/auth.py"]})
    llm = FakeLLM([{"verdict": "supersede_proposed", "entry_ids": [e.id], "next_step": "ask", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Bash", {"command": "sed -i s/a/b/ src/auth.py"}, "s1", history=[])
    assert res.first_mutating_write and res.briefing_only == [] and res.decision == "deny"


def test_soft_entry_counter_not_bumped_by_a_hard_deny(cfg, store):
    hard = make_entry(store, type="constraint", statement="Never touch the auth module.",
                      falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth.py"}])
    soft = make_entry(store, type="constraint", statement="Keep functions short.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [hard.id, soft.id], "next_step": "stop", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Write", {"file_path": "src/auth.py", "content": "x"}, "s1", history=[])
    assert res.decision == "deny" and res.briefing_only == [soft.id]
    counts = store.get_state("s1", "entry_denies", {})
    assert counts.get(hard.id) == 1 and soft.id not in counts
