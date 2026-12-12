"""A forbidden pattern trips only on matches the change adds (2026-12-12 triage, idea A)."""
import os

from helpers import make_entry

from epistemic_monitor.gate import GatePipeline, added_matches, run_tier0, BASELINE_MAX_BYTES

PAT = r"\bimport\s+pymongo\b|\bMongoClient\([^)]*\)"


def _entry(store, source="user"):
    return make_entry(store, source=source, confirmed=False, scope={"paths": ["src/db/*"]},
                      falsifiers=[{"kind": "diff_regex_forbidden", "pattern": PAT}])


def _edit(old, new, path="src/db/client.py", **kw):
    return {"file_path": path, "old_string": old, "new_string": new, **kw}


def _kinds(store, tool, ti, cwd):
    return [t.kind for t in run_tier0(store.active_entries(), tool, ti, str(cwd)).trips]


def test_added_matches_is_a_multiset_difference():
    assert added_matches(PAT, "import pymongo\nx=1", "import pymongo\nx=2") == []
    assert added_matches(PAT, "MongoClient(LEGACY)", "MongoClient(PROD)") == ["MongoClient(PROD)"]
    assert added_matches(PAT, "import pymongo", "import pymongo\nimport pymongo") == ["import pymongo"]
    assert added_matches(PAT, "import pymongo\ny", "y\nimport pymongo") == []   # a move adds nothing


def test_edit_keeping_a_forbidden_line_as_context_is_not_tripped(store, tmp_path):
    _entry(store)
    assert _kinds(store, "Edit", _edit("import pymongo\nx = 1", "import pymongo\nx = 2"), tmp_path) == []


def test_agent_entry_context_kept_is_allowed_by_the_pipeline(cfg, store):
    _entry(store, source="agent")
    res = GatePipeline(store, cfg, dm=None, llm=None).evaluate(
        "Edit", _edit("import pymongo\nx = 1", "import pymongo\nx = 2"), "s1")
    assert res.decision != "deny" and not res.trips


def test_user_entry_context_kept_is_not_denied_but_still_a_candidate(cfg, store):
    e = _entry(store)
    res = GatePipeline(store, cfg, dm=None, llm=None).evaluate(
        "Edit", _edit("import pymongo\nx = 1", "import pymongo\nx = 2"), "s1")
    assert not res.trips and res.decision != "deny"
    assert e.id in res.scoped_entries


def test_rewriting_the_forbidden_construct_in_place_trips(store, tmp_path):
    _entry(store)
    assert _kinds(store, "Edit", _edit("c = MongoClient(LEGACY)", "c = MongoClient(PROD_URI)"), tmp_path) == ["diff_regex_forbidden"]


def test_duplicating_the_forbidden_line_trips(store, tmp_path):
    _entry(store)
    assert _kinds(store, "Edit", _edit("import pymongo", "import pymongo\nimport pymongo"), tmp_path) == ["diff_regex_forbidden"]


def test_multiedit_is_compared_per_edit(store, tmp_path):
    _entry(store)
    smuggle = {"file_path": "src/db/client.py", "edits": [
        {"old_string": "import pymongo\n", "new_string": ""},
        {"old_string": "def f():", "new_string": "import pymongo\ndef f():"}]}
    assert _kinds(store, "MultiEdit", smuggle, tmp_path) == ["diff_regex_forbidden"]
    context = {"file_path": "src/db/client.py", "edits": [
        {"old_string": "import pymongo\nx = 1", "new_string": "import pymongo\nx = 2"}]}
    assert _kinds(store, "MultiEdit", context, tmp_path) == []


def test_replace_all_context_only_and_adding(store, tmp_path):
    _entry(store)
    assert _kinds(store, "Edit", _edit("import pymongo\nx", "import pymongo\ny", replace_all=True), tmp_path) == []
    assert _kinds(store, "Edit", _edit("x", "import pymongo", replace_all=True), tmp_path) == ["diff_regex_forbidden"]


def _write_file(tmp_path, rel, text):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_write_over_existing_file_compares_with_disk(store, tmp_path):
    _entry(store)
    p = _write_file(tmp_path, "src/db/client.py", "import pymongo\nx = 1\n")
    same = {"file_path": str(p), "content": "import pymongo\nx = 2\n"}
    assert _kinds(store, "Write", same, tmp_path) == []
    more = {"file_path": str(p), "content": "import pymongo\nc = MongoClient(URI)\n"}
    assert _kinds(store, "Write", more, tmp_path) == ["diff_regex_forbidden"]


def test_write_new_file_is_checked_absolutely(store, tmp_path):
    _entry(store)
    assert _kinds(store, "Write", {"file_path": str(tmp_path / "src/db/new.py"), "content": "import pymongo\n"},
                  tmp_path) == ["diff_regex_forbidden"]


def test_write_without_a_readable_baseline_fails_closed(store, tmp_path):
    _entry(store)
    big = _write_file(tmp_path, "src/db/big.py", "import pymongo\n" + "#" * (BASELINE_MAX_BYTES + 10))
    assert _kinds(store, "Write", {"file_path": str(big), "content": "import pymongo\n"}, tmp_path) == ["diff_regex_forbidden"]
    d = tmp_path / "src/db/dir.py"
    d.mkdir(parents=True)   # not a regular file
    assert _kinds(store, "Write", {"file_path": str(d), "content": "import pymongo\n"}, tmp_path) == ["diff_regex_forbidden"]


def test_write_through_symlink_compares_with_target(store, tmp_path):
    _entry(store)
    target = _write_file(tmp_path, "elsewhere/real.py", "import pymongo\n")
    link = tmp_path / "src/db/link.py"
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link)
    assert _kinds(store, "Write", {"file_path": str(link), "content": "import pymongo\nx = 1\n"}, tmp_path) == []


def test_notebook_and_bash_unchanged(store, tmp_path):
    _entry(store)
    assert _kinds(store, "NotebookEdit", {"notebook_path": "src/db/n.ipynb", "new_source": "import pymongo"},
                  tmp_path) == ["diff_regex_forbidden"]
