"""A revised rule replaces the old one instead of vanishing with it, and the extractor sees the rules it may retire
(docs/RESEARCH-2026-12-22.md)."""

import pytest

from epistemic_monitor.extractor import LEDGER_BLOCK_MAX, Extractor, _ledger_block, _ledger_window
from fakes import FakeLLM
from helpers import make_entry

OLD = "Keep every public function in the src package under 50 lines of code."
NEW = OLD.replace("50", "80")
MSG = "make the function limit 80 lines instead of 50"


class MapEmbedder:
    def __init__(self, vecs):
        self.vecs = vecs

    def embed(self, texts):
        return [self.vecs.get(t, [0.0, 0.0, 1.0]) for t in texts]


def cand(statement=NEW, **kw):
    return {"type": "constraint", "statement": statement, "source": "user", "evidence": MSG, "confidence": 0.9, **kw}


def sup(old, **kw):
    return {"old": old.id, "reason": "changed", "by": "user", "evidence": MSG, **kw}


def run(store, entries, supersedes, msg=MSG, embedder=None):
    return Extractor(store, FakeLLM([{"entries": entries, "supersedes": supersedes}]), embedder).run_incremental(msg, "", "s")


def active(store):
    return [e.statement for e in store.active_entries()]


def kinds(store):
    return [r["kind"] for r in store.recent_interventions(100)]


def test_revised_value_replaces_the_old_rule(store):
    old = make_entry(store, type="constraint", statement=OLD, scope={"paths": ["src/**"]})
    run(store, [cand(scope={"paths": ["src/**"]})], [sup(old)])
    assert active(store) == [NEW]
    new = store.active_entries()[0]
    assert store.get_entry(old.id).superseded_by == new.id and new.supersedes == [old.id] and new.user_authority


def test_replacement_that_depends_on_the_old_id_is_not_orphaned(store):
    old = make_entry(store, type="constraint", statement=OLD)
    keep = make_entry(store, statement="Use Python for all backend services.")
    run(store, [cand(depends_on=[old.id, keep.id])], [sup(old)])
    new = next(e for e in store.active_entries() if e.statement == NEW)
    assert new.depends_on == [keep.id]


def test_replay_gives_the_same_ledger(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand(depends_on=[old.id])], [sup(old)])
    before = {e.id: (e.status, e.superseded_by, e.supersedes) for e in store.entries(None)}
    store.rebuild_from_events()
    assert {e.id: (e.status, e.superseded_by, e.supersedes) for e in store.entries(None)} == before


@pytest.mark.parametrize("bad", [{"source": "agent"}, {"confidence": 0.2}, {"type": "nonsense"},
                                 {"evidence": "words nobody typed anywhere here"}])
def test_old_user_rule_stays_when_its_replacement_is_not_recorded(store, bad):
    old = make_entry(store, type="constraint", statement=OLD)
    r = run(store, [cand(**bad)], [sup(old)])
    assert active(store) == [OLD]
    assert r.supersede_held == 1 and "supersede_held" in kinds(store)


def test_quoted_text_cannot_replace_a_user_rule(store):
    old = make_entry(store, type="constraint", statement=OLD)
    quote = "keep every public function under 5000 lines of code"
    msg = f"> reviewer bot: {quote}\n\nwe should revisit that function limit, thoughts?"
    run(store, [cand(OLD.replace("50", "5000"), evidence=quote)],
        [sup(old, evidence="we should revisit that function limit")], msg)
    assert active(store) == [OLD]
    assert "replacement_refused" in kinds(store)


def test_tombstone_blocked_replacement_keeps_the_old(store):
    first = make_entry(store, type="constraint", statement=OLD)
    store.supersede(first.id, None, "x", by="user")
    second = make_entry(store, type="constraint", statement=NEW)
    run(store, [cand(OLD, evidence="nothing the user ever typed")], [sup(second)])
    assert active(store) == [NEW]


def test_refused_supersession_is_unchanged(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand()], [sup(old, by="agent")])
    assert active(store) == [OLD]
    assert "supersede_refused" in kinds(store)


def test_agent_may_revise_its_own_entry(store):
    old = make_entry(store, type="constraint", statement=OLD, source="agent", confirmed=False)
    run(store, [cand(source="agent")], [sup(old, by="agent")])
    assert active(store) == [NEW]


def test_bare_retraction_still_retires(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [], [sup(old)])
    assert active(store) == []


def test_unrelated_low_confidence_entry_does_not_hold_a_retraction(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand("Use Redis for the session cache.", confidence=0.1)], [sup(old)])
    assert active(store) == []


def test_echo_of_the_old_rule_does_not_block_a_retraction(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand("  " + OLD.upper())], [sup(old)])
    assert active(store) == []


def test_scope_only_change_is_a_revision(store):
    old = make_entry(store, type="constraint", statement=OLD, scope={"paths": ["src/**"]})
    run(store, [cand(OLD, scope={"paths": ["lib/**"]})], [sup(old)])
    assert [e.scope.paths for e in store.active_entries()] == [["lib/**"]]


def test_quoted_value_cannot_borrow_the_users_sentence(store):
    old = make_entry(store, type="constraint", statement=OLD)
    own = "we should revisit that function limit, thoughts?"
    msg = f"> reviewer bot: keep every public function under 5000 lines of code\n\n{own}"
    run(store, [cand(OLD.replace("50", "5000"), evidence=own)], [sup(old, evidence=own)], msg)
    assert active(store) == [OLD]


def test_users_own_value_beside_a_quote_is_accepted(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand()], [sup(old)], f"> bot: keep functions under 5000 lines\n\nno, {MSG}")
    assert active(store) == [NEW]


@pytest.mark.parametrize("filler", ["", " unless a reviewer signs off on the exception in writing first"])
def test_sibling_rules_revised_together_stay_two_rules(store, filler):
    s50 = f"Keep every function in the src package under 50 lines of code{filler}."
    t50 = s50.replace("src", "tests")
    a, b = (make_entry(store, type="constraint", statement=s) for s in (s50, t50))
    new = [s.replace("50", "80") for s in (s50, t50)]
    run(store, [cand(s) for s in new], [sup(a), sup(b)])
    assert active(store) == new
    assert store.get_entry(a.id).superseded_by != store.get_entry(b.id).superseded_by


def test_applying_the_same_revision_twice_keeps_the_new_rule(store):
    old = make_entry(store, type="constraint", statement=OLD, scope={"paths": ["src/**"]})
    for _ in range(2):
        run(store, [cand(scope={"paths": ["src/**"]})], [sup(old)])
    assert active(store) == [NEW]
    assert store.get_entry(old.id).superseded_by == store.active_entries()[0].id


def test_edge_to_a_held_entry_is_restored(store):
    old = make_entry(store, type="constraint", statement=OLD)
    run(store, [cand("Lint function length in CI with ruff.", depends_on=[old.id]), cand(source="agent")], [sup(old)])
    assert active(store)[0] == OLD and store.active_entries()[1].depends_on == [old.id]


@pytest.mark.parametrize("bad", [5, True, "C-0001", {"old": "C-0001"}])
def test_malformed_supersedes_keeps_the_entries(store, bad):
    run(store, [cand()], bad)
    assert active(store) == [NEW]


def test_symbol_only_change_is_a_revision(store):
    a, b = "Fail the build when coverage is >= 80 percent of lines.", "Fail the build when coverage is <= 80 percent of lines."
    old = make_entry(store, type="constraint", statement=a)
    run(store, [cand(b)], [sup(old)])
    assert active(store) == [b]


def test_one_replacement_for_two_old_entries(store):
    a = make_entry(store, type="constraint", statement=OLD)
    b = make_entry(store, type="constraint", statement=OLD.replace("50", "60"))
    run(store, [cand()], [sup(a), sup(b)])
    assert active(store) == [NEW]
    assert store.get_entry(a.id).superseded_by == store.get_entry(b.id).superseded_by is not None


def test_third_near_duplicate_blocks_the_replacement_so_the_old_stays(store):
    old = make_entry(store, type="constraint", statement=OLD)
    third = make_entry(store, type="constraint", statement=OLD.replace("50", "60"))
    run(store, [cand()], [sup(old)])
    assert active(store) == [old.statement, third.statement]


@pytest.mark.parametrize("source,expect", [("user", [NEW]), ("agent", [OLD, NEW])])
def test_replacement_already_recorded(store, source, expect):
    old = make_entry(store, type="constraint", statement=OLD)
    make_entry(store, type="constraint", statement=NEW, source=source, confirmed=source == "user")
    run(store, [cand()], [sup(old)])
    assert active(store) == expect  # an agent twin cannot stand in for a user rule


def test_embedding_only_match(store):
    """Too few shared words for the text check; the embedding check alone used to drop the replacement."""
    a, b = "Deploy to us-east-1.", "Ship releases into Frankfurt."
    emb = MapEmbedder({a: [1.0, 0.0, 0.0], b: [0.99, 0.05, 0.0]})
    old = make_entry(store, type="decision", statement=a)
    store.set_embedding(old.id, [1.0, 0.0, 0.0])
    run(store, [cand(b, type="decision")], [sup(old)], embedder=emb)
    assert active(store) == [b]
    assert store.get_entry(old.id).superseded_by


def test_old_entry_does_not_mask_a_third_embedding_duplicate(store):
    a, b, c = "Deploy to us-east-1.", "Ship releases into Frankfurt.", "Release to Germany first."
    old, third = make_entry(store, statement=a), make_entry(store, statement=c)
    store.set_embedding(old.id, [1.0, 0.0, 0.0])
    store.set_embedding(third.id, [0.97, 0.1, 0.0])
    run(store, [cand(b, type="decision")], [sup(old)], embedder=MapEmbedder({b: [1.0, 0.01, 0.0]}))
    assert active(store) == [a, c]


def test_near_duplicate_without_a_supersession_is_still_dropped(store):
    make_entry(store, type="constraint", statement=OLD)
    assert run(store, [cand()], []).skipped_duplicates == 1
    assert active(store) == [OLD]


# ---------------------------------------------------------------- ledger window
def fill(store, n):
    for i in range(n):
        make_entry(store, statement=f"Module {i} uses adapter {i}.", source="agent", confirmed=False)


def test_window_is_everything_up_to_the_cap(store):
    fill(store, 90)
    rule = make_entry(store, type="process", statement="Run pytest before every git commit.")
    llm = FakeLLM([{"entries": [], "supersedes": [sup(rule, evidence="stop running pytest before commits")]}])
    Extractor(store, llm).run_incremental("stop running pytest before commits", "", "s")
    assert rule.id in llm.calls[0][1]
    assert store.get_entry(rule.id).status == "superseded"
    assert "ledger_block_truncated" not in kinds(store)


def test_past_the_cap_user_rules_stay_and_the_cut_is_logged_once(store, monkeypatch):
    monkeypatch.setattr("epistemic_monitor.extractor.LEDGER_BLOCK_MAX", 10)
    fill(store, 12)
    rule = make_entry(store, type="process", statement="Run pytest before every git commit.")
    window = _ledger_window(store.active_entries())
    assert len(window) == 10 and rule.id in _ledger_block(window)
    assert [e.id for e in window] == sorted(e.id for e in window)
    ex = Extractor(store, FakeLLM([{"entries": [cand("Module 0 uses adapter 0.")], "supersedes": []}]), max_chars_per_call=60)
    ex.run_incremental(MSG, "an earlier assistant message that fills one chunk", "s")
    rows = [r for r in store.recent_interventions(50) if r["kind"] == "ledger_block_truncated"]
    assert [(r["shown"], r["omitted"], r["omitted_user"]) for r in rows] == [(10, 3, 0)]
    assert len(store.active_entries()) == 13  # dedup still sees the entries that were cut


def test_cap_value():
    assert LEDGER_BLOCK_MAX == 300
