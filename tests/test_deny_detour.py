"""Deny text and detour routes (arXiv 2611.37500 "From Denial to Detour"; review 2026-12-16).

A deny must not hint at another route to the denied effect, and the routes an agent takes after a deny (in-place
editors, inline scripts, `git checkout -- f`, a Bash write onto a path a rule scoped to the edit tools) must reach the
same entry the Edit reached."""
import pytest
from fakes import FakeDM
from helpers import make_entry
from test_hooks import _offline, _run

from epistemic_monitor.bash_classifier import WRITES_SOURCE, classify
from epistemic_monitor.gate import ADVISOR_SYSTEM, Trip, format_citation, run_tier0


# ---- the deny text
def test_citation_names_the_same_effect_rule(store):
    e = make_entry(store, type="constraint", statement="Never edit vendor/.")
    text = format_citation({e.id: e}, [Trip(e.id, "falsifier", "d")], "run pytest first")
    assert "Getting the same effect another way" in text and "ask the user" in text
    assert "Suggested next step: run pytest first" in text  # the compliant route stays (test_gate_pipeline)
    assert "Either revise the change" not in text


def test_advisor_is_told_next_step_must_comply():
    assert "never another way to get the same effect" in ADVISOR_SYSTEM


@pytest.mark.parametrize("kind,detail,hidden", [
    ("command_regex_forbidden", "command matches forbidden pattern 'rm\\\\s+-rf\\\\s+data'", "rm"),
    ("diff_regex_forbidden", "pattern '\\\\bMongoClient\\\\b' found in change", "MongoClient"),
    ("path_glob_forbidden", "path vendor/x.py matches forbidden glob vendor/*", "glob"),
])
def test_citation_hides_forbidding_patterns(store, kind, detail, hidden):
    e = make_entry(store, type="constraint", statement="Keep data.")
    text = format_citation({e.id: e}, [Trip(e.id, kind, detail)])
    assert hidden not in text.split("Keep data.")[1]
    if kind == "path_glob_forbidden":
        assert "vendor/x.py is ruled out by this entry" in text


def test_citation_keeps_required_step_detail(store):
    e = make_entry(store, type="process", statement="Run pytest before every commit.")
    d = "command matches 'git commit' but nothing matching 'pytest' ran in the last 20 tool calls"
    assert d in format_citation({e.id: e}, [Trip(e.id, "command_requires_prior", d)])


# ---- detour routes carry the path
@pytest.mark.parametrize("cmd", [
    "sed -i 's/postgres/mysql/' src/db.py",
    "sed -i.bak 's/a/b/' src/db.py",
    "sed -e s/a/b/ -i src/db.py",
    "sed --in-place=.bak s/a/b/ src/db.py",
    "perl -pi -e 's/a/b/' src/db.py",
    "python3 -c \"open('src/db.py','w').write('x')\"",
    "python3 -c \"import pathlib; pathlib.Path('src/db.py').write_text('x')\"",
    "python3 - <<'PY'\nimport pathlib\npathlib.Path('src/db.py').write_text('x')\nPY",
    "ruby -e 'File.write(\"src/db.py\",\"x\")'",
    "node -e \"require('fs').writeFileSync('src/db.py','x')\"",
    "git checkout stash@{0} -- src/db.py",
    "git restore src/db.py",
])
def test_detour_commands_name_the_file(cmd):
    c = classify(cmd)
    assert c.verdict == WRITES_SOURCE and "src/db.py" in c.paths, c.to_dict()


@pytest.mark.parametrize("cmd", ["sed -n 1p src/db.py", "sed 's/a/b/' src/db.py", "grep open src/db.py",
                                 "python3 -c \"print(open('src/db.py').read())\""])
def test_reads_stay_reads(cmd):
    assert classify(cmd).verdict != WRITES_SOURCE


def test_sed_operands_stop_at_redirection_and_separator():
    c = classify("sed -i s/a/b/ src/a.py > /dev/null; echo src/b.py")
    assert c.paths == ["src/a.py"]


def test_path_falsifier_trips_on_sed_detour(store, tmp_path):
    e = make_entry(store, type="constraint", statement="Never edit src/schema_gen.py; it is generated.",
                   falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/schema_gen.py"}])
    for tool, ti in [("Edit", {"file_path": "src/schema_gen.py", "old_string": "a", "new_string": "b"}),
                     ("Bash", {"command": "sed -i 's/a/b/' src/schema_gen.py"}),
                     ("Bash", {"command": "python3 -c \"import pathlib; pathlib.Path('src/schema_gen.py').write_text('x')\""})]:
        r = run_tier0(store.active_entries(), tool, ti, str(tmp_path))
        assert [t.entry_id for t in r.trips] == [e.id], (tool, ti)


def test_edit_tool_scope_covers_bash_writes(store, tmp_path):
    e = make_entry(store, type="constraint", statement="Never modify vendor/.",
                   scope={"paths": ["vendor/**"], "tools": ["Edit", "Write"]},
                   falsifiers=[{"kind": "path_glob_forbidden", "glob": "vendor/**"}])
    for cmd in ["sed -i s/a/b/ vendor/lib.py", "cp /tmp/lib.py vendor/lib.py"]:
        r = run_tier0(store.active_entries(), "Bash", {"command": cmd}, str(tmp_path))
        assert r.scoped_entries == [e.id] and r.trips, cmd
    # a read-only Bash call is still out of a tool-scoped entry's scope
    r = run_tier0(store.active_entries(), "Bash", {"command": "cat vendor/lib.py"}, str(tmp_path))
    assert r.scoped_entries == []
    # a Bash-only scope is unchanged for file-edit tools
    make_entry(store, type="constraint", statement="No pip installs.", scope={"tools": ["Bash"]})
    r = run_tier0(store.active_entries(), "Edit", {"file_path": "src/a.py", "old_string": "a", "new_string": "b"},
                  str(tmp_path))
    assert r.scoped_entries == []


# ---- the Stop turn check lists the newest, the process steps and the denied entries
def test_turn_check_lists_denied_and_process_entries_past_25(cfg, store, monkeypatch):
    dm = FakeDM(default=0.1)
    _offline(monkeypatch, dm=dm)
    for i in range(30):
        make_entry(store, statement=f"Decision number {i} about module m{i}.")
    proc = make_entry(store, type="process", statement="Run pytest before every commit.")
    late = make_entry(store, statement="Use PostgreSQL 16, not 15.")
    store.set_state("s1", "entry_denies", {late.id: 1, "D-0002": 0})
    store.close()
    _run("stop", {"last_assistant_message": "Done: I upgraded the database and committed the change. " * 3,
                  "stop_hook_active": False}, cfg)
    listed = [x["id"] for x in dm.calls[-1]["state"]["entries"]]
    assert len(listed) == 25 and listed[0] == late.id and proc.id in listed


# ---- second round (diff review 2026-12-16): quoted text is never a command or an operand
@pytest.mark.parametrize("cmd", [
    "sed -n 's/foo -i bar/x/p' vendor/x.py",
    "awk '{print}' f | sed 's/ -i/ x/'",
    "perl -ne 'print if / -i/' src/a.py",
    "perl -ne print -- -i.txt",
    "sed -e s/x/y/ -- -i",
    "git commit -m 'use sed -i to fix vendor/x.py'",
    "echo 'sed -i s/a/b/ vendor/x.py'",
    "grep -rn \"open('vendor/x.py', 'w')\" .",
    "cat <<'EOF'\nPath('vendor/x.py').write_text('x')\nEOF",
    "echo \"Path('src/a.py').write_text('x')\"",
    "git log --grep \"writeFileSync('src/a.js'\"",
])
def test_quoted_mentions_are_not_writes(cmd):
    assert classify(cmd).verdict != WRITES_SOURCE, classify(cmd).to_dict()


@pytest.mark.parametrize("cmd,paths", [
    ("sed -i 's/a/b/;s/c/d/' vendor/x.py", ["vendor/x.py"]),
    ("sed -i 's/a|b/c/' vendor/x.py", ["vendor/x.py"]),
    ("sed -i '' s/a/b/ vendor/x.py", ["vendor/x.py"]),
    ("git restore --staged src/a.py", []),
    ("git restore -s HEAD~1 src/a.py", ["src/a.py"]),
    ("find . -exec sed -i 's/a/b/' {} +", []),
    ("sudo sed -i s/a/b/ src/s.py", ["src/s.py"]),
    ("bash <<EOF\nsed -i s/a/b/ src/q.py\nEOF", ["src/q.py"]),
])
def test_operand_paths(cmd, paths):
    assert classify(cmd).paths == paths, classify(cmd).to_dict()
