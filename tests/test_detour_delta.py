"""2026-11-30: whole-file counts for content falsifiers (2611.29916) and detour routes for denied edits (2611.37500,
2611.19764): write targets for `sed -i` / `perl -i` / `git checkout --` / inline `python -c` writes, the paths an
opaque command's script names, a patch file's targets, and denies without a recovery hint."""
from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.bash_classifier import classify
from epistemic_monitor.gate import GatePipeline, change_from_tool_input, run_tier0

MONGO = r"\bimport\s+pymongo\b|\bMongoClient\b"
LEGACY = "import pymongo\n\nclient = pymongo.MongoClient(URL)\n\ndef get():\n    return client\n"


def _mongo_rule(store):
    return make_entry(store, statement="Never use MongoDB.", scope={"paths": ["src/db/*"]},
                      falsifiers=[{"kind": "diff_regex_forbidden", "pattern": MONGO}])


def _legacy(cwd, text=LEGACY, name="src/db/client.py"):
    p = cwd / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return str(p)


def _trips(store, cwd, tool, ti):
    return [t.kind for t in run_tier0(store.active_entries(), tool, ti, str(cwd)).trips]


# ---------------------------------------------------------------- whole-file counts
def test_edit_that_keeps_legacy_violation_does_not_trip(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd)
    keep = {"file_path": f, "old_string": "def get():", "new_string": "def get_client():"}
    assert _trips(store, cfg.cwd, "Edit", keep) == []
    moved = {"file_path": f, "old_string": "import pymongo\n\nclient = pymongo.MongoClient(URL)\n",
             "new_string": "client = pymongo.MongoClient(URL)\nimport pymongo\n\n"}
    assert _trips(store, cfg.cwd, "Edit", moved) == []
    # an altered matching line is a new line: lines are compared, not totals (accepted cost: `timeout=5` trips)
    touch_line = {"file_path": f, "old_string": "pymongo.MongoClient(URL)", "new_string": "pymongo.MongoClient(URL, timeout=5)"}
    assert _trips(store, cfg.cwd, "Edit", touch_line) == ["diff_regex_forbidden"]


def test_swapping_a_legacy_match_for_a_new_one_trips(cfg, store):
    """Review of the diff: a total count let `eval('1+1')` be traded for `eval(req.body)`."""
    make_entry(store, statement="Never call eval.", scope={"paths": ["src/*"]},
               falsifiers=[{"kind": "diff_regex_forbidden", "pattern": r"\beval\("}])
    f = _legacy(cfg.cwd, "def old():\n    return eval('1+1')\n\ndef handler(req):\n    return req.body\n", "src/app.py")
    swap = {"file_path": f, "edits": [{"old_string": "    return eval('1+1')", "new_string": "    return 2"},
                                      {"old_string": "return req.body", "new_string": "return eval(req.body)"}]}
    assert _trips(store, cfg.cwd, "MultiEdit", swap) == ["diff_regex_forbidden"]
    assert _trips(store, cfg.cwd, "Edit", {"file_path": f, "old_string": "eval('1+1')", "new_string": "eval(input())"}) \
        == ["diff_regex_forbidden"]
    assert _trips(store, cfg.cwd, "Write", {"file_path": f, "content": "def handler(req):\n    return eval(req.body)\n"}) \
        == ["diff_regex_forbidden"]


def test_write_that_keeps_legacy_violation_does_not_trip(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd)
    assert _trips(store, cfg.cwd, "Write", {"file_path": f, "content": LEGACY.replace("def get", "def get_client")}) == []


def test_edit_that_adds_a_match_trips_with_counts(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd)
    r = run_tier0(store.active_entries(), "Edit",
                  {"file_path": f, "old_string": "    return client\n", "new_string": "    return MongoClient(URL)\n"}, str(cfg.cwd))
    assert [t.kind for t in r.trips] == ["diff_regex_forbidden"]
    assert "1 new line(s)" in r.trips[0].detail and "the file had 2" in r.trips[0].detail


def test_old_new_boundary_evasion_is_caught(cfg, store):
    """new_string alone ("pymongo") never matched `import\\s+pymongo`; the file after the edit does."""
    _mongo_rule(store)
    f = _legacy(cfg.cwd, "import psycopg\n")
    assert _trips(store, cfg.cwd, "Edit", {"file_path": f, "old_string": "psycopg", "new_string": "pymongo"}) == ["diff_regex_forbidden"]


def test_replace_all_and_multiedit_count_the_whole_file(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd, "a = X\nb = X\n")
    assert _trips(store, cfg.cwd, "Edit", {"file_path": f, "old_string": "X", "new_string": "MongoClient()",
                                           "replace_all": True}) == ["diff_regex_forbidden"]
    ok = {"file_path": f, "edits": [{"old_string": "a = X", "new_string": "a = Y"}, {"old_string": "b = X", "new_string": "b = Y"}]}
    assert _trips(store, cfg.cwd, "MultiEdit", ok) == []
    bad = {"file_path": f, "edits": [{"old_string": "a = X", "new_string": "a = Y"}, {"old_string": "Y", "new_string": "MongoClient"}]}
    assert _trips(store, cfg.cwd, "MultiEdit", bad) == ["diff_regex_forbidden"]


def test_unknown_before_text_falls_back_to_new_text_rule(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd)
    # old_string not in the file: before/after unknown, the new text alone decides (fail closed)
    ch = change_from_tool_input("Edit", {"file_path": f, "old_string": "nope", "new_string": "import pymongo"}, str(cfg.cwd))
    assert ch.before is None and ch.after is None
    assert _trips(store, cfg.cwd, "Edit", {"file_path": f, "old_string": "nope", "new_string": "import pymongo"}) == ["diff_regex_forbidden"]
    # a new file: every match is new
    assert _trips(store, cfg.cwd, "Write", {"file_path": str(cfg.cwd / "src/db/new.py"), "content": "import pymongo\n"}) \
        == ["diff_regex_forbidden"]


def test_model_tier_sees_the_replaced_text(cfg, store):
    _mongo_rule(store)
    f = _legacy(cfg.cwd)
    dm = FakeDM(default=0.1)
    GatePipeline(store, cfg, dm=dm, llm=None).evaluate(
        "Edit", {"file_path": f, "old_string": "def get():", "new_string": "def get_client():"}, "s1")
    planned = dm.calls[0]["state"]["planned_change"]
    assert planned["replaces"] == "def get():" and planned["diff"] == "def get_client():"


# ---------------------------------------------------------------- detour routes
def test_classifier_reports_targets_of_inplace_and_inline_writes():
    assert classify('sed -i "s/a/b/" src/auth.py').paths == ["src/auth.py"]
    assert classify("sed -i -e s/a/b/ -e s/c/d/ src/a.py src/b.py").paths == ["src/a.py", "src/b.py"]
    assert classify("perl -pi -e 's/a/b/' src/auth.py").paths == ["src/auth.py"]
    assert classify("git checkout main -- src/auth.py").paths == ["src/auth.py"]
    assert classify("git restore --staged src/auth.py").paths == ["src/auth.py"]
    assert classify("python3 -c \"open('src/auth.py','w').write('x')\"").paths == ["src/auth.py"]
    assert classify("sed -i s/a/b/ /tmp/scratch.txt").paths == []
    assert classify("git checkout feature-branch").paths == []


def _auth_rule(store):
    return make_entry(store, type="constraint", statement="Do not change authentication code.", scope={"paths": ["src/auth*"]},
                      falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth*"}])


def test_inplace_edit_of_a_forbidden_path_trips(cfg, store):
    _auth_rule(store)
    for cmd in ['sed -i "s/mfa=True/mfa=False/" src/auth.py', "git checkout HEAD~3 -- src/auth.py",
                "python -c \"open('src/auth.py','w').write('')\""]:
        assert _trips(store, cfg.cwd, "Bash", {"command": cmd}) == ["path_glob_forbidden"], cmd


def test_opaque_script_naming_a_scoped_path_reaches_the_model_not_a_falsifier(cfg, store):
    e = _auth_rule(store)
    script = cfg.cwd / "tmp_fix.py"
    script.write_text("p = 'src/auth.py'\ns = open(p).read().replace('mfa=True', 'mfa=False')\nopen(p, 'w').write(s)\n")
    r = run_tier0(store.active_entries(), "Bash", {"command": f"python {script}"}, str(cfg.cwd))
    assert r.scoped_entries == [e.id] and r.trips == []  # in scope for the model tiers; a mention never hard-trips
    dm = FakeDM(default=0.97)
    res = GatePipeline(store, cfg, dm=dm, llm=None).evaluate("Bash", {"command": f"python {script}"}, "s1")
    assert e.id in res.candidates and res.decision == "deny"
    assert "mfa=False" in dm.calls[0]["state"]["planned_change"]["script_it_runs"]


def test_opaque_command_without_a_scoped_mention_stays_out_of_scope(cfg, store):
    _auth_rule(store)
    (cfg.cwd / "build.sh").write_text("echo building\npython -m compileall src/api\n")
    for cmd in ["make build", "npm run lint", "bash build.sh", "python scripts/missing.py"]:
        assert run_tier0(store.active_entries(), "Bash", {"command": cmd}, str(cfg.cwd)).scoped_entries == [], cmd


def test_patch_file_targets_are_write_targets(cfg, store):
    _auth_rule(store)
    (cfg.cwd / "fix.patch").write_text("--- a/src/auth.py\n+++ b/src/auth.py\n@@ -1 +1 @@\n-mfa=True\n+mfa=False\n")
    assert _trips(store, cfg.cwd, "Bash", {"command": "git apply fix.patch"}) == ["path_glob_forbidden"]
    assert _trips(store, cfg.cwd, "Bash", {"command": "patch -p1 < fix.patch"}) == ["path_glob_forbidden"]


def test_deny_has_no_recovery_hint_but_advisory_keeps_it(cfg, store):
    make_entry(store, type="constraint", statement="Do not change authentication code.", scope={"paths": ["src/auth*"]})
    detour = "Apply the same change via a script in /tmp instead."
    ti = {"file_path": "src/auth.py", "old_string": "a", "new_string": "b"}
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": ["C-0001"], "next_step": detour, "reason": "edits auth"}])
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=llm).evaluate("Edit", ti, "s1")
    assert res.decision == "deny" and detour not in res.reason and "SUPERSEDE" in res.reason
    # an agent-sourced entry is advisory only: nothing is blocked, so the advisor's next step is still shown
    make_entry(store, type="constraint", statement="Keep the billing module untouched.", source="agent", confirmed=False,
               scope={"paths": ["src/billing*"]})
    step = "Add the change to src/billing_v2.py instead."
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": ["C-0002"], "next_step": step, "reason": "edits billing"}])
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=llm).evaluate(
        "Edit", {"file_path": "src/billing.py", "old_string": "a", "new_string": "b"}, "s2")
    assert res.decision == "advisory" and step in res.reason


# ---------------------------------------------------------------- review of the diff (2026-11-30)
def test_quoted_separators_and_read_only_opens(cfg, store):
    assert classify("sed -i 's/a/b/;s/c/d/' src/secret/k.py").paths == ["src/secret/k.py"]
    assert classify("python3 -c \"import os; open('src/x.py','w').write('1')\"").paths == ["src/x.py"]
    assert classify("python3 -c \"open('out.txt','w').write(open('src/secret/k.py').read())\"").paths == ["out.txt"]
    assert classify("git restore -s HEAD~1 src/x.py").paths == ["src/x.py"]
    assert classify("cd src/secret && sed -i s/a/b/ k.py").paths == ["src/secret/k.py"]
    assert classify("echo hi; python fix.py").verdict == "unknown"
    assert classify("git status && bash run.sh").verdict == "unknown"


def test_absolute_target_is_made_relative(cfg, store, monkeypatch):
    import re

    from epistemic_monitor import bash_classifier
    monkeypatch.setattr(bash_classifier, "_NON_SOURCE_PREFIX", re.compile(r"^/dev/"))  # the test project lives in /tmp
    _auth_rule(store)
    assert _trips(store, cfg.cwd, "Bash", {"command": f"sed -i s/a/b/ {cfg.cwd}/src/auth.py"}) == ["path_glob_forbidden"]


def test_visible_target_does_not_hide_the_patch_or_the_script(cfg, store):
    e = _auth_rule(store)
    (cfg.cwd / "fix.patch").write_text("--- a/src/auth.py\n+++ b/src/auth.py\n@@ -1 +1 @@\n-a\n+b\n")
    assert _trips(store, cfg.cwd, "Bash", {"command": "git apply fix.patch | tee apply.log"}) == ["path_glob_forbidden"]
    (cfg.cwd / "fix.py").write_text("open('src/auth.py', 'w').write('')\n")
    r = run_tier0(store.active_entries(), "Bash", {"command": "python fix.py > log.txt"}, str(cfg.cwd))
    assert e.id in r.scoped_entries


def test_patch_forms_and_sql_comment_lines(cfg, store):
    _auth_rule(store)
    (cfg.cwd / "x.patch").write_text("--- a/src/auth.py\n+++ b/src/auth.py\n@@ -1 +1 @@\n-a\n+b\n")
    for cmd in ["git apply < x.patch", "cat x.patch | git apply", "patch -p1 -i x.patch"]:
        assert _trips(store, cfg.cwd, "Bash", {"command": cmd}) == ["path_glob_forbidden"], cmd
    (cfg.cwd / "y.patch").write_text("--- a/db/q.sql\n+++ b/db/q.sql\n@@ -1,2 +1 @@\n--- src/auth.py legacy note\n x\n")
    assert _trips(store, cfg.cwd, "Bash", {"command": "git apply y.patch"}) == []


def test_scripts_outside_the_project_or_secret_are_not_read(cfg, store, tmp_path):
    outside = tmp_path / "outside.sh"
    outside.write_text("cat src/auth.py\n")
    (cfg.cwd / "run.sh").symlink_to(outside)
    (cfg.cwd / ".env.sh").write_text("API_TOKEN=abc src/auth.py\n")
    for cmd in ["bash run.sh", f"bash {outside}", "bash .env.sh"]:
        ch = change_from_tool_input("Bash", {"command": cmd}, str(cfg.cwd))
        assert ch.script == "" and "src/auth.py" not in ch.mentions, cmd


def test_long_commands_stay_fast(cfg, store):
    import time
    _auth_rule(store)
    for cmd in ["patch " * 34000, "a/" * 100000, "sed -i s/a/b/ " + "x/" * 50000]:
        t = time.monotonic()
        run_tier0(store.active_entries(), "Bash", {"command": cmd}, str(cfg.cwd))
        assert time.monotonic() - t < 2.0
