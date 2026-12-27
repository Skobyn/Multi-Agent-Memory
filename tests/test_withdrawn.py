"""Prompts the user took back (/rewind, Esc) stop binding (docs/RESEARCH-2026-12-27.md). The row shapes follow real
transcripts from Claude Code 2.1.358."""
import json
import time

import pytest
from fakes import FakeLLM
from helpers import make_entry
from test_hooks import _logged, _offline, _run

from epistemic_monitor import cli, withdrawn
from epistemic_monitor.extractor import Extractor, source_prompt
from epistemic_monitor.hooks import PENDING_PROMPTS
from epistemic_monitor.pinning import render_briefing
from epistemic_monitor.store import LedgerStore
from epistemic_monitor.transcript import KIND_USER_TEXT, Turn, read_turns

RULE = "From now on never use MongoDB in this project."
PYMONGO = {"tool_name": "Write", "tool_use_id": "t1", "tool_input": {"file_path": "db.py", "content": "import pymongo\n"}}


def user(uid, parent, pid, text):
    return {"type": "user", "uuid": uid, "parentUuid": parent, "promptId": pid, "sessionId": "s1",
            "message": {"role": "user", "content": text}}


def reply(uid, parent, text="ok"):
    return {"type": "assistant", "uuid": uid, "parentUuid": parent, "sessionId": "s1",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def boundary(uid="b"):
    return {"type": "system", "subtype": "compact_boundary", "uuid": uid, "parentUuid": None}


MARK = {"type": "last-prompt", "explicit": True, "leafUuid": "00000000-0000-0000-0000-000000000000", "sessionId": "s1"}
BASE = [user("u1", None, "p1", "start"), reply("a1", "u1")]
GHOST = [user("u2", "a1", "p2", RULE), reply("a2", "u2", "Understood, I will not use MongoDB in this project.")]


def write(tmp_path, rows):
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(p)


def rule(statement="Never use MongoDB in this project.", evidence=RULE, source="user", **kw):
    return {"type": "constraint", "statement": statement, "evidence": evidence, "source": source, "confidence": 0.9,
            "falsifiers": [{"kind": "diff_regex_forbidden", "pattern": "(?i)mongo"}], **kw}


def ghost_entry(store, pid="p2", source="user", confirmed=True, session="s1", **kw):
    e = make_entry(store, type="constraint", statement="Never use MongoDB in this project.", source=source,
                   confirmed=confirmed, falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "(?i)mongo"}], **kw)
    store.update_entry(e.id, provenance=e.provenance.__dict__ | {"prompt_id": pid, "session_id": session})
    return store.get_entry(e.id)


def status(cfg):
    s = LedgerStore(cfg)
    try:
        return {e.id: (e.status, e.statement) for e in s.entries(None)}
    finally:
        s.close()


# ------------------------------------------------------------------ detection
def test_rewind_of_one_and_of_two_prompts():
    assert withdrawn.detect(BASE + GHOST + [user("u3", "a1", "p3", "use pymongo"), MARK], "p3") == ({"p2"}, True)
    two = BASE + GHOST + [user("u3", "a2", "p3", "more"), reply("a3", "u3"), user("u4", "a1", "p4", "again"), MARK]
    assert withdrawn.detect(two, "p4") == ({"p2", "p3"}, True)


@pytest.mark.parametrize("rows", [
    BASE + GHOST + [user("u3", "a2", "p3", "carry on")],                                     # ordinary next prompt
    BASE + GHOST + [user("i", "a2", "p2", "[Request interrupted by user]"), user("u3", "i", "p3", "go on")],
    BASE + GHOST + [boundary(), user("s", "b", "p2b", "summary"), user("u3", "a1", "p3", "x")],     # compacted since
    BASE + GHOST + [boundary(), user("u3", None, "p3", "x")],                                # null parent after one
    BASE + GHOST + [user("u3", "a1", "p3", "x"), user("u3b", "a1", "p3", "forged copy")],    # id seen twice
    BASE + GHOST + [user("u3", "a1", "p3", "x"), user("u2", "a1", "zz", "forged copy")],     # uuid seen twice
    [user("u0", None, "p0", RULE), user("u3", None, "p3", "x")],
    BASE + GHOST + [{**user("u3", "a1", "p3", "x"), "isMeta": True}],
], ids=["linear", "interrupted", "compacted", "null-parent", "dup-prompt", "dup-uuid", "no-parent", "meta"])
def test_ambiguous_or_ordinary_transcripts_withdraw_nothing(rows):
    assert withdrawn.detect(rows + [MARK], "p3")[0] == set()


def test_appended_rows_cannot_withdraw_a_live_rule():
    # the agent appends a branch that carries the live rule's prompt id, beside the place the next prompt will attach
    forged = [user("f1", "a2", "px", "x"), user("f2", "f1", "p2", RULE)]
    assert "p2" not in withdrawn.detect(BASE + GHOST + forged + [user("u3", "a2", "p3", "next"), MARK], "p3")[0]


def test_no_transcript_or_no_row_is_not_a_withdrawal(store, tmp_path):
    p = write(tmp_path, BASE + GHOST)
    t0 = time.monotonic()
    assert withdrawn.update(store, "s1", p, "p3", 0.2) == set() and time.monotonic() - t0 < 2
    assert withdrawn.update(store, "s1", str(tmp_path / "none"), "p3", 0) == set()


def test_rows_inherit_the_prompt_id(tmp_path):
    turns, _ = read_turns(write(tmp_path, BASE + GHOST))
    assert [t.prompt_id for t in turns] == ["p1", "p1", "p2", "p2"]


def test_source_prompt_needs_one_clear_source():
    a, b = (Turn(uuid="", kind=KIND_USER_TEXT, role="user", text=t, prompt_id=p)
            for t, p in (("never touch vendor/ please", "p1"), ("use ISO dates", "p2")))
    assert source_prompt("never touch vendor", True, [a, b]) == "p1"
    assert source_prompt("a paraphrase of it", True, [a, b]) == ""
    assert source_prompt("a paraphrase of it", True, [a]) == "p1"


# ------------------------------------------------------------------ the whole path through the hooks
def test_rewound_rule_no_longer_denies_and_the_user_is_told_once(cfg, store, tmp_path, monkeypatch):
    _offline(monkeypatch, llm=FakeLLM([{"entries": [rule()]}, {"entries": []}]))
    store.close()
    _run("user_prompt_submit", {"prompt": RULE, "prompt_id": "p2", "transcript_path": write(tmp_path, BASE + GHOST[:1])}, cfg)
    assert _run("pre_tool_use", PYMONGO, cfg)["hookSpecificOutput"]["permissionDecision"] == "deny"
    # within the 20 s debounce: a withdrawal does not wait for it
    path = write(tmp_path, BASE + GHOST + [user("u3", "a1", "p3", "Create db.py with pymongo"), MARK])
    _run("user_prompt_submit", {"prompt": "Create db.py with pymongo", "prompt_id": "p3", "transcript_path": path}, cfg)
    assert status(cfg)["C-0001"][0] == "unknown_current"
    out = _run("pre_tool_use", PYMONGO, cfg) or {}
    assert out.get("hookSpecificOutput", {}).get("permissionDecision") != "deny"
    first = _run("stop", {"last_assistant_message": "done"}, cfg)
    assert "C-0001" in first["systemMessage"] and "took back" in first["systemMessage"]
    assert _run("stop", {"last_assistant_message": "done"}, cfg) is None


def test_rule_repeated_in_the_replacement_is_kept(cfg, store, tmp_path, monkeypatch):
    ghost_entry(store)
    text = "Never use MongoDB in this project, thanks."
    llm = FakeLLM([{"entries": [rule(evidence=text)]}])   # the same statement: dedup against the ghost would drop it
    _offline(monkeypatch, llm=llm)
    store.close()
    path = write(tmp_path, BASE + GHOST + [user("u3", "a1", "p3", text), MARK])
    _run("user_prompt_submit", {"prompt": text, "prompt_id": "p3", "transcript_path": path}, cfg)
    assert {k: v[0] for k, v in status(cfg).items()} == {"C-0001": "unknown_current", "C-0002": "active"}
    assert "C-0001" not in llm.calls[0][1] and "I will not use MongoDB" not in llm.calls[0][1]
    assert _run("pre_tool_use", PYMONGO, cfg)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_failed_extraction_keeps_the_old_rule_until_the_worker_has_read_the_replacement(cfg, store, tmp_path, monkeypatch):
    ghost_entry(store)
    _offline(monkeypatch, llm=FakeLLM(["not json"]))
    store.close()
    text = "Never use MongoDB in this project, thanks."
    path = write(tmp_path, BASE + GHOST + [user("u3", "a1", "p3", text), MARK])
    _run("user_prompt_submit", {"prompt": text, "prompt_id": "p3", "transcript_path": path}, cfg)
    assert status(cfg)["C-0001"][0] == "active"
    _offline(monkeypatch, llm=FakeLLM([{"entries": [rule(evidence=text)]}]))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    assert cli.extract_prompts(["--session", "s1"]) == 0
    assert {k: v[0] for k, v in status(cfg).items()} == {"C-0001": "unknown_current", "C-0002": "active"}


def test_short_replacement_suspends_without_a_model_call(cfg, store, tmp_path, monkeypatch):
    ghost_entry(store)
    llm = FakeLLM([])
    _offline(monkeypatch, llm=llm)
    store.close()
    path = write(tmp_path, BASE + GHOST + [user("u3", "a1", "p3", "go on"), MARK])
    _run("user_prompt_submit", {"prompt": "go on", "prompt_id": "p3", "transcript_path": path}, cfg)
    assert status(cfg)["C-0001"][0] == "unknown_current" and llm.calls == []


def test_queued_prompt_that_was_taken_back_is_never_extracted(cfg, store, tmp_path, monkeypatch):
    llm = FakeLLM([{"entries": []}])
    _offline(monkeypatch, llm=llm)
    store.set_state("s1", "last_extraction_ts", time.time())
    store.close()
    _run("user_prompt_submit", {"prompt": RULE, "prompt_id": "p2", "transcript_path": write(tmp_path, BASE + GHOST[:1])}, cfg)
    s = LedgerStore(cfg)
    assert s.get_state("s1", PENDING_PROMPTS) == [{"text": RULE, "prompt_id": "p2"}]
    s.set_state("s1", "last_extraction_ts", 0)
    s.close()
    path = write(tmp_path, BASE + GHOST[:1] + [user("u3", "a1", "p3", "Create db.py with pymongo"), MARK])
    _run("user_prompt_submit", {"prompt": "Create db.py with pymongo", "prompt_id": "p3", "transcript_path": path}, cfg)
    assert len(llm.calls) == 1 and "never use MongoDB" not in llm.calls[0][1]


def test_extraction_that_finishes_after_the_rewind_adds_nothing(store):
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})
    old = make_entry(store)
    out = Extractor(store, FakeLLM([{"entries": [rule()], "supersedes": [{"old": old.id, "by": "user", "evidence": RULE}]}])
                    ).run_incremental(RULE, "", "s1", None, "p2")
    assert out.added == [] and store.get_entry(old.id).status == "active"


def test_compaction_skips_the_abandoned_branch(cfg, store, tmp_path, monkeypatch):
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})
    llm = FakeLLM([{"entries": []}])
    _offline(monkeypatch, llm=llm)
    store.close()
    _run("pre_compact", {"trigger": "manual", "transcript_path":
                         write(tmp_path, BASE + GHOST + [user("u3", "a1", "p3", "use pymongo here"), MARK])}, cfg)
    assert "use pymongo here" in llm.calls[0][1]
    assert "never use MongoDB" not in llm.calls[0][1] and "I will not use MongoDB" not in llm.calls[0][1]


# ------------------------------------------------------------------ what it must not touch
def test_only_entries_of_that_prompt_and_session(store):
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})
    mine = ghost_entry(store)
    ghost_entry(store, pid="p1"); ghost_entry(store, pid=""); ghost_entry(store, session="s2")
    ghost_entry(store, source="agent", confirmed=True)   # confirmed by the user: a separate act
    own = ghost_entry(store, source="agent", confirmed=False)
    assert [e.id for e in withdrawn.ghosts(store, "s1", {"p3"})] == [mine.id, own.id]
    withdrawn.suspend(store, "s1", {"p3"}, ["use pymongo"], [])
    assert store.get_entry(mine.id).status == "unknown_current" and store.get_entry(own.id).status == "retired"


def test_suspension_cascades_nothing_survives_a_rebuild_and_needs_the_user_to_undo(store):
    e = ghost_entry(store)
    dep = make_entry(store, type="process", statement="Run the postgres tests before a commit.", depends_on=[e.id])
    store.withdraw(e.id, "p2", "s1")
    store.rebuild_from_events()
    assert store.get_entry(e.id).status == "unknown_current" and store.get_entry(dep.id).status == "active"
    assert "took back" in render_briefing(store.active_entries(), store.needs_review(), 25, 10000)
    assert not store.resolve(e.id, keep=True) and store.get_entry(e.id).status == "unknown_current"
    assert store.resolve(e.id, keep=True, by="user")
    assert store.get_entry(e.id).status == "active" and store.get_entry(e.id).revoked_by is None


def test_agent_cannot_restate_a_withdrawn_rule_but_the_user_can(store):
    store.withdraw(ghost_entry(store).id, "p2", "s1")
    said = Turn(uuid="", kind="assistant_text", role="assistant", text="I never use MongoDB in this project.")
    out = Extractor(store, FakeLLM([{"entries": [rule(source="agent", evidence=said.text)]}])).run([said], "s1")
    assert out.added == [] and out.resurrection_blocked == 1
    out = Extractor(store, FakeLLM([{"entries": [rule()]}])).run_incremental(RULE, "", "s1", None, "p9")
    assert [e.provenance.prompt_id for e in out.added] == ["p9"]


def test_a_supersession_made_in_a_withdrawn_prompt_is_reported_not_undone(cfg, store, tmp_path, monkeypatch):
    old = make_entry(store)
    _offline(monkeypatch, llm=FakeLLM([{"entries": []}]))
    store.close()
    text = f"SUPERSEDE {old.id}: moving to MongoDB"
    _run("user_prompt_submit", {"prompt": text, "prompt_id": "p2", "transcript_path": write(tmp_path, BASE + [user("u2", "a1", "p2", text)])}, cfg)
    path = write(tmp_path, BASE + [user("u2", "a1", "p2", text), user("u3", "a1", "p3", "keep going with the schema"), MARK])
    _run("user_prompt_submit", {"prompt": "keep going with the schema", "prompt_id": "p3", "transcript_path": path}, cfg)
    assert status(cfg)[old.id][0] == "superseded"
    assert old.id in _run("stop", {"last_assistant_message": "ok"}, cfg)["systemMessage"]
    assert _logged(cfg, "prompt_withdrawn")[-1]["prompts"] == ["p2"]


# ------------------------------------------------------------------ found by the reviewers of the finished diff
def test_second_terminal_on_the_same_session_is_not_a_rewind(store, tmp_path):
    rows = BASE + GHOST + [user("u3", "a1", "p3", "typed in the other terminal")]   # the same fork, without the mark
    assert withdrawn.detect(rows, "p3") == ({"p2"}, False)
    assert withdrawn.update(store, "s1", write(tmp_path, rows), "p3", 0.2) == set()
    later = rows + [reply("a3", "u3"), user("u4", "a3", "p4", "next"), MARK]        # a mark of a later prompt
    assert withdrawn.detect(later, "p3")[1] is False


def _submit(cfg, tmp_path, text, rows=None, pid="p3"):
    path = write(tmp_path, rows or BASE + GHOST + [user("u3", "a1", "p3", text), MARK])
    _run("user_prompt_submit", {"prompt": text, "prompt_id": pid, "transcript_path": path}, cfg)


def test_rule_the_user_chose_to_keep_stays(cfg, store, tmp_path, monkeypatch):
    e = ghost_entry(store)
    _offline(monkeypatch, llm=FakeLLM([{"entries": []}]))
    _submit(cfg, tmp_path, "Create db.py with pymongo")
    assert store.resolve(e.id, keep=True, by="user")
    _submit(cfg, tmp_path, "Create db.py with pymongo")
    assert status(cfg)[e.id][0] == "active"


@pytest.mark.parametrize("text", ["Never use MongoDB in this project.", "x" * 13000 + " never use MongoDB in this project"])
def test_repeated_rule_the_model_missed_is_kept(cfg, store, tmp_path, monkeypatch, text):
    e = ghost_entry(store, evidence="never use MongoDB in this project")
    _offline(monkeypatch, llm=FakeLLM([{"entries": []}]))
    store.close()
    _submit(cfg, tmp_path, text)
    assert status(cfg)[e.id][0] == "active" and _logged(cfg, "withdrawn_kept")


def test_reversal_in_the_replacement_does_not_count_as_repeating(cfg, store, tmp_path, monkeypatch):
    e = ghost_entry(store, evidence="never use MongoDB")
    _offline(monkeypatch, llm=FakeLLM([{"entries": []}]))
    store.close()
    _submit(cfg, tmp_path, "use MongoDB for the store")
    assert status(cfg)[e.id][0] == "unknown_current"


def test_only_a_run_that_read_the_replacement_suspends(cfg, store, tmp_path, monkeypatch):
    e = ghost_entry(store)
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})   # p3 is still being extracted by another hook
    store.append_state("s1", PENDING_PROMPTS, {"text": "an older unrelated prompt", "prompt_id": "p1"}, 8)
    _offline(monkeypatch, llm=FakeLLM([{"entries": []}]))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    store.close()
    _submit(cfg, tmp_path, "go on", BASE + [user("u4", "a1", "p4", "go on")], "p4")
    assert cli.extract_prompts(["--session", "s1"]) == 0
    assert status(cfg)[e.id][0] == "active"


def test_replacement_taken_back_as_well(store):
    e = ghost_entry(store)
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3", "p3": "p4"})
    assert withdrawn.ghosts(store, "s1", {"p3"}) == [] and [g.id for g in withdrawn.ghosts(store, "s1", {"p4"})] == [e.id]


def test_rule_restated_in_another_session_survives(store):
    e = ghost_entry(store)
    Extractor(store, FakeLLM([{"entries": [rule()]}])).run_incremental(RULE, "", "s1", None, "p2")   # same prompt again
    assert store.get_entry(e.id).provenance.prompt_id == "p2"
    Extractor(store, FakeLLM([{"entries": [rule()]}])).run_incremental(RULE, "", "s2", None, "p7")
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})
    assert withdrawn.ghosts(store, "s1", {"p3"}) == []


def test_user_can_restate_a_withdrawn_rule_with_a_loose_quote(store):
    store.withdraw(ghost_entry(store).id, "p2", "s1")
    out = Extractor(store, FakeLLM([{"entries": [rule(evidence="avoid that document database everywhere")]}])
                    ).run_incremental("keep the mongo ban please", "", "s1", None, "p9")
    assert len(out.added) == 1


def test_suspend_twice_tells_the_user_once(store):
    ghost_entry(store)
    store.set_state("s1", withdrawn.STATE_IDS, {"p2": "p3"})
    assert len(withdrawn.suspend(store, "s1", {"p3"}, [], [])) == 1 and withdrawn.suspend(store, "s1", {"p3"}, [], []) == []
    assert withdrawn.pop_notice(store, "s1").count("C-0001") == 1


def test_missing_file_costs_no_wait_and_odd_rows_do_not_lose_the_prompt(cfg, store, tmp_path, monkeypatch):
    t0 = time.monotonic()
    assert withdrawn.update(store, "s1", str(tmp_path / "none"), "p3", 3) == set() and time.monotonic() - t0 < 0.5
    llm = FakeLLM([{"entries": [rule()]}])
    _offline(monkeypatch, llm=llm)
    store.close()
    odd = {"type": "system", "subtype": "compact_boundary", "uuid": "z", "parentUuid": ["x"], "compactMetadata": "odd"}
    _submit(cfg, tmp_path, RULE, BASE + [odd, user("u3", "a1", "p3", RULE), MARK])
    assert status(cfg)["C-0001"][0] == "active"
