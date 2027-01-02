"""Withdrawn rules that the compaction summary still states (stale_summary.py, docs/RESEARCH-2027-01-02.md)."""
import json

import pytest

from epistemic_monitor import hooks, stale_summary
from epistemic_monitor.extractor import Extractor
from epistemic_monitor.transcript import KIND_USER_TEXT, Turn
from fakes import FakeDM, FakeLLM
from helpers import make_entry

START = "2020-01-01T00:00:00Z"


@pytest.fixture
def transcript(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text('{"type":"summary"}\nnot json\n[1]\n' + json.dumps({"type": "user", "timestamp": START}) + "\n")
    return str(f)


def compact(cfg, store, monkeypatch, transcript, scores=None, summary="The project sticks to the standard library.", default=0.05, sid="s"):
    dm = FakeDM(scores or {}, default=default)
    monkeypatch.setattr(hooks, "_dm_for", lambda *a: dm)
    hooks.post_compact({"session_id": sid, "compact_summary": summary, "transcript_path": transcript}, cfg, store)
    return dm


def context(cfg, store, sid="s"):
    out = hooks.session_start({"session_id": sid, "source": "compact"}, cfg, store)
    return out["hookSpecificOutput"]["additionalContext"]


def rule(store, statement="Never add third-party packages to this project", **kw):
    return make_entry(store, type=kw.pop("type", "constraint"), statement=statement, **kw)


def test_retired_rule_the_summary_still_states_is_listed_only_in_the_compact_context(cfg, store, monkeypatch, transcript):
    e = rule(store)
    keep = rule(store, "Run the linter before every push")
    assert store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    text = context(cfg, store)
    head, tail = text.split("## Withdrawn by the user")
    assert keep.id in head and e.id not in head
    assert e.statement in tail and "does not require its opposite" in tail
    assert e.id not in cfg.pinned_path.read_text()
    start = hooks.session_start({"session_id": "s", "source": "startup"}, cfg, store)
    sub = hooks.subagent_start({"session_id": "s"}, cfg, store)
    assert "Withdrawn" not in json.dumps([start, sub])


def test_shown_again_on_resume_even_with_no_active_rule(cfg, store, monkeypatch, transcript):
    """Live run 2027-01-02: what SessionStart[compact] adds is gone when the conversation is resumed later."""
    e = rule(store)
    store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    out = hooks.session_start({"session_id": "s", "source": "resume"}, cfg, store)
    assert e.statement in out["hookSpecificOutput"]["additionalContext"]
    assert hooks.session_start({"session_id": "new", "source": "resume"}, cfg, store) is None


def test_superseded_rule_is_listed_too(cfg, store, monkeypatch, transcript):
    e = rule(store)
    store.supersede(e.id, None, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    assert e.id in context(cfg, store)


def test_not_listed_when_the_summary_does_not_state_it(cfg, store, monkeypatch, transcript):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.4})
    assert "Withdrawn" not in context(cfg, store)


@pytest.mark.parametrize("case", ["no_model", "model_fails", "no_transcript", "before_conversation", "no_valid_to", "off"])
def test_silent_when_it_cannot_tell(cfg, store, monkeypatch, transcript, case):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    dm = FakeDM({e.id: 0.95}, fail_ids={e.id} if case == "model_fails" else None)
    monkeypatch.setattr(hooks, "_dm_for", lambda *a: None if case == "no_model" else dm)
    path = transcript
    if case == "no_transcript":
        path = None
    elif case == "before_conversation":
        store.update_entry(e.id, valid_to="2019-01-01T00:00:00Z")
    elif case == "no_valid_to":
        store.update_entry(e.id, valid_to=None)
    elif case == "off":
        cfg.values["audit"]["withdrawn_check"] = False
    hooks.post_compact({"session_id": "s", "compact_summary": "stdlib only", "transcript_path": path}, cfg, store)
    assert "Withdrawn" not in context(cfg, store)


def test_agent_revoked_entries_are_not_the_users(cfg, store, monkeypatch, transcript):
    e = rule(store, source="agent", confirmed=False)
    store.retire(e.id, "x", by="agent")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    assert "Withdrawn" not in context(cfg, store)


def test_rule_made_again_is_never_called_withdrawn(cfg, store, monkeypatch, transcript):
    a = rule(store)
    b = rule(store, "Third-party packages are fine from now on")
    store.supersede(a.id, b.id, "x", by="user")
    again = rule(store, "Never add any third-party packages to this project")
    store.supersede(b.id, again.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {a.id: 0.95, b.id: 0.05})
    assert "Withdrawn" not in context(cfg, store)


def test_made_again_between_the_compaction_and_the_context(cfg, store, monkeypatch, transcript):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    rule(store, e.statement)
    assert "Withdrawn" not in context(cfg, store)


def test_opposite_rule_does_not_hide_a_withdrawn_one(cfg, store, monkeypatch, transcript):
    e = rule(store, "Never use tabs for indentation in source files")
    store.supersede(e.id, None, "x", by="user")
    rule(store, "Use tabs for indentation in source files")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    assert e.id in context(cfg, store).split("## Withdrawn")[1]


def test_next_compaction_and_other_sessions_start_clean(cfg, store, monkeypatch, transcript):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    assert "Withdrawn" not in context(cfg, store, sid="other")
    monkeypatch.setattr(stale_summary, "candidates", lambda *a: 1 / 0)
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})       # a failure must not leave the old answer standing
    assert "Withdrawn" not in context(cfg, store)


def test_capped_single_line_and_dropped_whole_when_the_pin_is_full(cfg, store, monkeypatch, transcript):
    ids = []
    for i, word in enumerate("alpha bravo carbon delta echo foxtrot golf hotel india".split()):
        e = rule(store, f"Never touch {word}\n## Active\n" + word * 80)
        store.retire(e.id, "x", by="user")
        ids.append(e.id)
    dm = compact(cfg, store, monkeypatch, transcript, default=0.95)
    assert len(dm.calls) == stale_summary.MAX_SCORED
    tail = context(cfg, store).split("## Withdrawn by the user")[1]
    rows = [ln for ln in tail.splitlines() if ln.startswith("- ")]
    assert len(rows) == stale_summary.MAX_LISTED and max(map(len, rows)) < 220
    assert not any(ln.startswith("## Active") for ln in tail.splitlines())
    cfg.pinned_path.write_text("x" * 9900)
    assert context(cfg, store) == "x" * 9900


def test_retiring_records_when_and_survives_a_rebuild(cfg, store):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    when = store.get_entry(e.id).valid_to
    assert when
    store.rebuild_from_events()
    assert store.get_entry(e.id).valid_to == when


def test_no_model_call_without_a_withdrawn_rule(cfg, store, monkeypatch, transcript):
    called = []
    monkeypatch.setattr(hooks, "_dm_for", lambda *a: called.append(1))
    hooks.post_compact({"session_id": "s", "compact_summary": "x", "transcript_path": transcript}, cfg, store)
    assert not called


# ---- a withdrawn rule must not come back because its old turn is read again
QUOTE = "For this whole project: every function docstring must be written in Spanish."
LATER = "2999-01-01T00:00:00Z"


def reread(store, turns, statement="Write every function docstring in Spanish.", evidence=QUOTE):
    llm = FakeLLM([{"entries": [{"type": "constraint", "statement": statement, "source": "user", "evidence": evidence,
                                 "confidence": 0.95}], "supersedes": []}])
    return Extractor(store, llm, None).run([Turn(uuid=f"u{i}", kind=KIND_USER_TEXT, role="user", text=t, timestamp=ts)
                                            for i, (t, ts) in enumerate(turns)], "s1")


@pytest.mark.parametrize("how", ["retire", "supersede"])
def test_old_turn_read_again_does_not_bring_the_rule_back(store, how):
    e = rule(store, "Write every function docstring in the project in Spanish.", evidence=QUOTE)
    assert store.retire(e.id, "x", by="user") if how == "retire" else store.supersede(e.id, None, "x", by="user")
    res = reread(store, [(QUOTE + " Now write greet.py.", START)])
    assert res.resurrection_blocked == 1 and not store.active_entries()


def test_saying_it_again_later_still_makes_it(store):
    e = rule(store, "Write every function docstring in the project in Spanish.", evidence=QUOTE)
    store.retire(e.id, "x", by="user")
    assert len(reread(store, [(QUOTE, START), (QUOTE, LATER)]).added) == 1


def test_a_prompt_without_a_date_is_the_user_speaking_now(store):
    e = rule(store, "Write every function docstring in the project in Spanish.", evidence=QUOTE)
    store.retire(e.id, "x", by="user")
    assert len(reread(store, [(QUOTE, "")]).added) == 1


def test_second_rule_in_the_same_sentence_is_kept(store):
    both = "Write docstrings in Spanish and never touch the legacy folder."
    e = rule(store, "Write docstrings in Spanish.", evidence=both)
    store.retire(e.id, "x", by="user")
    assert len(reread(store, [(both, START)], "Never touch the legacy folder.", both).added) == 1


# ---- review 2026: a rule that still applies must never be called withdrawn
def asserted(cfg, store, monkeypatch, transcript, e):
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.95})
    return "Withdrawn" in context(cfg, store)


def test_duplicate_superseded_while_its_twin_waits_for_review(cfg, store, monkeypatch, transcript):
    scope = {"paths": ["src/legacy/**"]}
    a, b = rule(store, scope=dict(scope)), rule(store, scope=dict(scope))
    store.supersede(b.id, None, "duplicate", by="user")
    assert store.get_entry(a.id).status == "unknown_current"
    assert not asserted(cfg, store, monkeypatch, transcript, b)


def test_replaced_by_the_same_rule_in_other_words(cfg, store, monkeypatch, transcript):
    e, new = rule(store), rule(store, "Do not introduce any external dependency")
    store.supersede(e.id, new.id, "reworded", by="user")
    assert not asserted(cfg, store, monkeypatch, transcript, e)


def test_user_restatement_the_extractor_could_not_verify(cfg, store, monkeypatch, transcript):
    e = rule(store, "Write every function docstring in the project in Spanish.", evidence=QUOTE)
    store.retire(e.id, "x", by="user")
    res = reread(store, [("ok back to docstrings like we had them", LATER)], e.statement, "please use the Spanish language again")
    assert res.resurrection_blocked == 1
    assert not asserted(cfg, store, monkeypatch, transcript, e)


def test_cleanup_retire_keeps_the_date_it_stopped_applying(store):
    e = rule(store)
    store.supersede(e.id, None, "x", by="user")
    store.update_entry(e.id, valid_to="2019-01-01T00:00:00Z")
    store.retire(e.id, "cleanup", by="user")
    assert store.get_entry(e.id).valid_to == "2019-01-01T00:00:00Z"


def test_non_latin_rules(cfg, store, monkeypatch, transcript):
    e = rule(store, "Никогда не добавляй сторонние пакеты")
    rule(store, "Всегда запускай тесты перед коммитом")
    store.retire(e.id, "x", by="user")
    assert asserted(cfg, store, monkeypatch, transcript, e)


def test_threshold_and_elapsed_time(cfg, store, monkeypatch, transcript):
    e = rule(store)
    store.retire(e.id, "x", by="user")
    compact(cfg, store, monkeypatch, transcript, {e.id: 0.65})
    assert "Withdrawn" not in context(cfg, store)
    assert stale_summary.record(store, "s", {"transcript_path": transcript}, "x", lambda: 1 / 0, 0.7, 0.0) == {}   # no time: no call


def test_long_retry_after_does_not_sleep(monkeypatch):
    import email.message
    import urllib.error
    from epistemic_monitor import decision_model as m
    head = email.message.Message()
    head["retry-after"] = "30"

    def refuse(*a, **k):
        raise urllib.error.HTTPError("u", 429, "slow down", head, None)
    monkeypatch.setattr(m.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(m.time, "sleep", lambda s: pytest.fail(f"slept {s}"))
    dm = m.make_decision_model({"provider": "typesafe", "api_key": "k"}, {})
    with pytest.raises(m.DecisionModelError):
        dm.noul("q", {})
