"""Two user rules that differ in one value are two rules, and a reversal retires what blocks it (2026-12-26)."""
import os

import pytest
from fakes import FakeLLM
from helpers import make_entry

from epistemic_monitor.extractor import SYSTEM_PROMPT, Extractor
from epistemic_monitor.gate import GatePipeline

SIBLINGS = [
    ("Do not modify files in the infra/{} directory.", "prod", "staging"),
    ("Run the unit tests in packages/{} before every commit.", "api", "web"),
    ("Never push commits directly to the {} branch of this repository.", "main", "release"),
    ("Never delete any rows from the production {} table.", "customers", "invoices"),
    ("Outgoing API calls must time out after {} seconds.", "30", "60"),
]


def _item(statement, evidence, source="user", type="constraint"):
    return {"type": type, "statement": statement, "source": source, "evidence": evidence, "confidence": 0.9}


def _say(store, prompt, *items, supersedes=(), embedder=None, prev=""):
    llm = FakeLLM([{"entries": list(items), "supersedes": list(supersedes)}])
    return Extractor(store, llm, embedder).run_incremental(prompt, prev, "s1")


def _active(store):
    return {e.statement for e in store.active_entries()}


@pytest.mark.parametrize("template,a,b", SIBLINGS)
def test_sibling_rule_is_kept_across_turns(store, template, a, b):
    one, two = template.format(a), template.format(b)
    _say(store, one, _item(one, one))
    _say(store, two, _item(two, two))
    assert _active(store) == {one, two}
    assert all(e.user_authority for e in store.active_entries())
    assert store.duplicate_groups() == []   # and `ledger dedupe --apply` does not undo it


@pytest.mark.parametrize("template,a,b", SIBLINGS)
def test_sibling_rules_in_one_message(store, template, a, b):
    one, two = template.format(a), template.format(b)
    _say(store, f"{one} {two}", _item(one, one), _item(two, two))
    assert _active(store) == {one, two}


def test_rewording_of_the_same_quote_is_still_dropped(store):
    said = "check with me before you add a new runtime dependency to the project"
    _say(store, said, _item("Get user approval before adding a new runtime dependency to the project.", said))
    res = _say(store, said, _item("Get user confirmation before adding a new runtime dependency to the project.", said))
    assert res.skipped_duplicates == 1 and len(store.active_entries()) == 1


def test_agent_near_duplicate_is_still_dropped(store):
    one, two = "Do not modify files in the infra/prod directory.", "Do not modify files in the infra/staging directory."
    _say(store, one, _item(one, one))
    res = _say(store, "What is next?", _item(two, two, source="agent"), prev=two)
    assert res.skipped_duplicates == 1 and _active(store) == {one}


@pytest.mark.parametrize("prompt", [
    "Look at this comment:\n> Outgoing API calls must time out after 60 seconds.\nWhat do you think?",
    "The README says:\n```\nOutgoing API calls must time out after 60 seconds.\n```\nIs that right?",
])
def test_quoted_value_does_not_make_a_second_rule(store, prompt):
    one, two = "Outgoing API calls must time out after 30 seconds.", "Outgoing API calls must time out after 60 seconds."
    _say(store, one, _item(one, one))
    _say(store, prompt, _item(two, two))
    assert _active(store) == {one}


@pytest.mark.parametrize("prompt,prev", [
    ("The README says:\n> Outgoing API calls must time out after 60 seconds.\nIs 60 right?", ""),
    ("60 tests fail, please fix", "Outgoing API calls must time out after 60 seconds."),
])
def test_one_typed_word_does_not_vouch_for_someone_elses_sentence(store, prompt, prev):
    one, two = "Outgoing API calls must time out after 30 seconds.", "Outgoing API calls must time out after 60 seconds."
    _say(store, one, _item(one, one))
    _say(store, prompt, _item(two, two), prev=prev)
    assert _active(store) == {one}


def test_backticked_path_is_the_users_own_word(store):
    t = "Do not modify files in the `infra/{}` directory."
    for v in ("prod", "staging"):
        _say(store, t.format(v), _item(t.format(v), t.format(v)))
    assert len(store.active_entries()) == 2


def test_siblings_from_one_shared_quote(store):
    said = "Do not modify files in the infra/prod or infra/staging directory."
    a, b = (f"Do not modify files in the infra/{v} directory." for v in ("prod", "staging"))
    _say(store, said, _item(a, said), _item(b, said))
    assert _active(store) == {a, b}


def test_repeating_a_rule_with_extra_words_does_not_add_entries(store):
    base = "Run the unit tests in packages/api before every commit."
    _say(store, base, _item(base, base), embedder=_Same())
    for extra in ("Always run the unit tests in packages/api before every commit.",
                  "Please run the unit tests in packages/api before every commit.",
                  "Run all the unit tests in packages/api before every single commit."):
        _say(store, extra, _item(extra, extra))
        _say(store, extra, _item("Hands on: " + extra, extra), embedder=_Same())
    assert _active(store) == {base}


def test_dedupe_still_groups_agent_rewordings_but_not_typed_user_siblings(store):
    for w in ("approval", "confirmation"):
        s = f"Get user {w} before adding a new runtime dependency to the project."
        make_entry(store, statement=s, evidence=s, source="agent", confirmed=False)
    for v in ("prod", "staging"):   # `ledger add --user` stores no quote
        make_entry(store, type="constraint", statement=f"Do not modify files in the infra/{v} directory.")
    assert [[e.id for e in g] for g in store.duplicate_groups()] == [["D-0001", "D-0002"]]


class _Same:
    """Every statement gets the same vector: the embedding check alone would call everything a duplicate."""
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_embedding_match_keeps_the_sibling_and_drops_the_restatement(store):
    one, two = "Leave infra/prod alone.", "Leave infra/staging alone."
    _say(store, one, _item(one, one), embedder=_Same())
    _say(store, two, _item(two, two), embedder=_Same())
    assert _active(store) == {one, two}
    # whichever sibling the search returns first, the real duplicate behind it is still found
    for again in (one, two):
        res = _say(store, again, _item("Hands off: " + again.lower(), again), embedder=_Same())
        assert res.skipped_duplicates == 1
    assert len(store.active_entries()) == 2


def test_revoked_rule_stays_revoked_when_the_agent_rewords_it(store):
    e = make_entry(store, statement="Store all of the session data in MongoDB from now on.", evidence="store sessions in MongoDB")
    store.supersede(e.id, None, "changed my mind", by="user")
    said = "Store all of the user session data in MongoDB from now on."
    res = _say(store, "ok, continue", _item(said, said, source="agent", type="decision"), prev=said)
    assert res.resurrection_blocked == 1 and not store.active_entries()


# ---------------------------------------------------------------- a reversal retires the agent rule that blocks it
def _edit(store, cfg, text, sid="s1"):
    return GatePipeline(store, cfg).evaluate("Edit", {"file_path": "src/x.py", "new_string": text}, sid)


def test_prompt_asks_for_agent_entries_that_forbid_the_new_choice():
    assert "if it forbids the user's new\nchoice, emit a \"supersedes\" record for it too" in SYSTEM_PROMPT


def test_reversal_clears_the_blocking_agent_rule_only(store, cfg):
    pg = make_entry(store)
    agent = dict(type="constraint", source="agent", confirmed=False)
    block = make_entry(store, statement="Do not add a MongoDB client.",
                       falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "pymongo"}], **agent)
    make_entry(store, statement="Never log raw card numbers.",
               falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "log.*card"}], **agent)
    make_entry(store, type="constraint", statement="Never use eval.",
               falsifiers=[{"kind": "diff_regex_forbidden", "pattern": r"eval\("}])
    assert _edit(store, cfg, "import pymongo", "before").decision == "deny"
    said = "Switch the primary database to MongoDB."
    _say(store, said, supersedes=[{"old": i, "reason": "reversed", "by": "user", "evidence": said} for i in (pg.id, block.id)])
    assert _edit(store, cfg, "import pymongo").decision == "allow"
    assert store.get_state("s1", "denies", 0) == 0
    assert _edit(store, cfg, "eval(x)").decision == "deny"
    assert _edit(store, cfg, "log(card)").decision == "deny"
    res = _say(store, "ok", _item("Do not add a MongoDB client.", "Do not add a MongoDB client", source="agent"))
    assert res.resurrection_blocked == 1


def test_retiring_an_agent_entry_leaves_user_rules_in_the_same_scope_enforced(store):
    scope = {"paths": ["src/db/**"]}
    block = make_entry(store, type="constraint", statement="Do not add a MongoDB client.", source="agent", confirmed=False, scope=scope)
    rule = make_entry(store, type="constraint", statement="Never drop a table without a backup.", scope=scope, depends_on=[block.id])
    other = make_entry(store, type="premise", statement="The schema lives in one file.", source="agent", confirmed=False, scope=scope)
    assert store.supersede(block.id, None, "reversed", by="user")
    assert store.get_entry(rule.id).status == "active"
    assert store.get_entry(other.id).status == "unknown_current"
    store.rebuild_from_events()
    assert store.get_entry(rule.id).status == "active"


# ---------------------------------------------------------------- live (opt-in)
@pytest.mark.skipif(os.environ.get("EM_LIVE_TESTS") != "1", reason="live model call")
def test_live_reversal_and_question(store):
    from epistemic_monitor.llm import make_llm
    make_entry(store)
    block = make_entry(store, type="constraint", statement="Do not add a MongoDB client.", source="agent", confirmed=False)
    ex = Extractor(store, make_llm(store.config.section("extractor")), None)
    ex.run_incremental("How hard would it be to switch the primary database to MongoDB?", "Tests pass.", "s1")
    assert store.get_entry(block.id).status == "active"
    ex.run_incremental("Switch the primary database to MongoDB.", "Tests pass.", "s1")
    assert store.get_entry(block.id).status == "superseded"
