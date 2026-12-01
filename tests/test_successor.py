"""A reversal's replacement entry stays active (review 2026-12-01, arXiv 2611.34762 triage).

Before the fix every extractor supersession was recorded with no successor, so the same-scope cascade marked the
brand-new replacement ``unknown_current``: the user's new decision was neither pinned nor gated."""
import json

from fakes import FakeLLM
from helpers import make_entry

from epistemic_monitor import hooks, mcp_server
from epistemic_monitor.extractor import Extractor
from epistemic_monitor.pinning import render_pinned
from epistemic_monitor.transcript import KIND_USER_TEXT, Turn

DB = {"paths": ["src/db/**"], "tools": [], "topics": []}


def _turns():
    return [Turn(uuid="u-9", kind=KIND_USER_TEXT, role="user",
                 text="Switch to SQLite as the primary database instead of PostgreSQL. Never edit migrations by hand.")]


def _sqlite(**kw):
    return dict({"type": "decision", "statement": "Use SQLite as the primary database.", "source": "user",
                 "evidence": "Switch to SQLite as the primary database", "turn_uuid": "u-9", "scope": DB,
                 "confidence": 0.9}, **kw)


def _sup(**kw):
    return dict({"old": "D-0001", "reason": "user switched to SQLite", "by": "user",
                 "evidence": "Switch to SQLite as the primary database instead of PostgreSQL"}, **kw)


def _setup(store):
    make_entry(store, scope=DB)                                                       # D-0001 PostgreSQL (user)
    make_entry(store, type="constraint", statement="Keep connection pooling enabled in the db client.", scope=DB)


def test_replacement_stays_active_and_is_linked(store):
    _setup(store)
    res = Extractor(store, FakeLLM([{"entries": [_sqlite()], "supersedes": [_sup()]}]), None).run(_turns(), "s1")
    assert res.superseded[0]["ok"] is True
    new = res.added[0]
    assert store.get_entry(new.id).status == "active"
    assert store.get_entry("D-0001").superseded_by == new.id
    assert "D-0001" in store.get_entry(new.id).supersedes
    # the sibling constraint lies inside the successor's scope: its premise still holds
    assert store.get_entry("C-0001").status == "active"
    pinned = render_pinned(store.active_entries(), None, 25, 10000)
    assert "SQLite" in pinned and "PostgreSQL as the primary" not in pinned


def test_explicit_replaced_by_index_wins(store):
    _setup(store)
    other = _sqlite(statement="Use SQLite WAL mode for the db file.", evidence="Switch to SQLite")
    data = {"entries": [other, _sqlite()], "supersedes": [_sup(replaced_by=1)]}
    res = Extractor(store, FakeLLM([data]), None).run(_turns(), "s1")
    assert store.get_entry("D-0001").superseded_by == res.added[1].id
    assert all(store.get_entry(e.id).status == "active" for e in res.added)


def test_ambiguous_successor_unlinked_but_same_run_entries_spared(store):
    _setup(store)
    two = [_sqlite(), _sqlite(statement="Use SQLite WAL mode for the db file.", evidence="Switch to SQLite")]
    res = Extractor(store, FakeLLM([{"entries": two, "supersedes": [_sup()]}]), None).run(_turns(), "s1")
    assert store.get_entry("D-0001").status == "superseded" and store.get_entry("D-0001").superseded_by is None
    assert all(store.get_entry(e.id).status == "active" for e in res.added)  # spared from the cascade
    assert store.get_entry("C-0001").status == "unknown_current"               # older sibling: premise may have moved


def test_bare_user_retraction_keeps_cascade(store):
    _setup(store)
    assert store.supersede("D-0001", None, "dropping it", by="user")
    assert store.get_entry("C-0001").status == "unknown_current"


def test_spare_survives_rebuild(store):
    _setup(store)
    Extractor(store, FakeLLM([{"entries": [_sqlite(), _sqlite(statement="Use SQLite WAL mode for the db file.",
                                                                evidence="Switch to SQLite")],
                               "supersedes": [_sup()]}]), None).run(_turns(), "s1")
    before = {e.id: e.status for e in store.entries(None)}
    store.rebuild_from_events()
    assert {e.id: e.status for e in store.entries(None)} == before


def test_review_list_shown_with_no_active_entries(cfg, store):
    make_entry(store, scope=DB)
    make_entry(store, type="constraint", statement="Keep connection pooling enabled in the db client.", scope=DB,
               source="agent", confirmed=False)
    assert store.supersede("D-0001", None, "retired", by="user")
    assert not store.active_entries() and store.needs_review()
    out = hooks._session_start({"session_id": "s1", "source": "startup"}, cfg, store)
    assert out and "Needs review" in json.dumps(out)
    text = json.dumps(mcp_server.call_tool("ledger_briefing", {}, cfg, store))
    assert "Needs review" in text and "no active entries" not in text


# --- review of the finished diff (2026-12-01) ------------------------------------------------------------------
TXT = "Switch to SQLite as the primary database instead of PostgreSQL."


def test_replacement_from_an_earlier_chunk_is_linked(store):
    make_entry(store, scope=DB)
    turns = [Turn(uuid="u-9", kind=KIND_USER_TEXT, role="user", text=TXT + " " + "x" * 300),
             Turn(uuid="u-10", kind=KIND_USER_TEXT, role="user", text=TXT + " " + "y" * 300)]
    llm = FakeLLM([{"entries": [_sqlite()], "supersedes": []}, {"entries": [], "supersedes": [_sup()]}])
    res = Extractor(store, llm, None, max_chars_per_call=400).run(turns, "s1")
    assert res.calls == 2
    new = res.added[0]
    assert store.get_entry(new.id).status == "active" and store.get_entry("D-0001").superseded_by == new.id


def test_replacement_that_depends_on_old_is_not_orphaned(store):
    make_entry(store, scope=DB)
    res = Extractor(store, FakeLLM([{"entries": [_sqlite(depends_on=["D-0001"])], "supersedes": [_sup()]}]),
                    None).run(_turns(), "s1")
    assert store.get_entry(res.added[0].id).status == "active"


def test_superseding_an_entry_added_in_the_same_run_is_not_cancelled(store):
    make_entry(store, scope=DB)
    res = Extractor(store, FakeLLM([{"entries": [_sqlite()], "supersedes": [_sup(old="D-0002")]}]),
                    None).run(_turns(), "s1")
    assert res.superseded[0]["ok"] is True
    d2 = store.get_entry("D-0002")
    assert d2.status == "superseded" and d2.superseded_by is None and "D-0002" not in d2.supersedes


def test_store_refuses_self_succession(store):
    make_entry(store, scope=DB, source="agent", confirmed=False)
    assert store.supersede("D-0001", "D-0001", "x", by="agent")
    assert store.get_entry("D-0001").status == "superseded"


def test_unrelated_pathless_entries_are_not_linked(store):
    make_entry(store, statement="Use tabs for indentation.", scope={"paths": [], "tools": [], "topics": ["style"]})
    data = {"entries": [_sqlite(scope={"paths": [], "tools": [], "topics": ["db"]})],
            "supersedes": [_sup(evidence="Switch to SQLite as the primary database")]}
    res = Extractor(store, FakeLLM([data]), None).run(_turns(), "s1")
    assert store.get_entry("D-0001").superseded_by is None
    assert not store.get_entry(res.added[0].id).supersedes
    # a shared topic links them
    make_entry(store, statement="Use Redis for caching.", scope={"paths": [], "tools": [], "topics": ["cache"]})
    old = store.active_entries()[-1].id
    data = {"entries": [_sqlite(statement="Use memcached for caching.", scope={"paths": [], "tools": [], "topics": ["Cache"]})],
            "supersedes": [_sup(old=old, evidence="Switch to SQLite as the primary database")]}
    res = Extractor(store, FakeLLM([data]), None).run(_turns(), "s1")
    assert store.get_entry(old).superseded_by == res.added[0].id


def test_briefing_with_only_review_items_has_no_empty_active_header(store):
    from epistemic_monitor.pinning import render_briefing
    make_entry(store, type="constraint", statement="Keep connection pooling enabled in the db client.", scope=DB)
    text = render_briefing([], store.active_entries(), 25, 10000)
    assert "no active decisions" in text and "Needs review" in text and "not overridable" not in text
