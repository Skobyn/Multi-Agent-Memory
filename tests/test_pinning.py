from epistemic_monitor.pinning import hard_overflow, render_pinned, render_pinned_ex, rank_entries
from epistemic_monitor.schema import Entry, Provenance
from helpers import make_entry


def test_hard_tier_is_never_truncated(store):
    for i in range(6):
        make_entry(store, type="constraint", statement=f"Never touch module {i}. " + "x" * 200)
    out = render_pinned(store.active_entries(), None, max_entries=2, max_chars=600)
    for i in range(6):
        assert f"Never touch module {i}." in out


def test_long_entry_does_not_hide_shorter_ones(store):
    make_entry(store, type="premise", statement="long " * 400, source="agent", confirmed=False)
    short = make_entry(store, type="premise", statement="Short premise.", source="agent", confirmed=False)
    out = render_pinned(store.active_entries(), None, max_entries=25, max_chars=1500)
    assert short.id in out and "run `/ledger list`" in out


def test_omitted_ids_listed_and_newest_wins_ties(store):
    old = make_entry(store, type="premise", statement="Old premise.", source="agent", confirmed=False)
    new = make_entry(store, type="premise", statement="New premise.", source="agent", confirmed=False)
    new.valid_from = "2099-01-01T00:00:00Z"
    ranked = rank_entries([old, new])
    assert ranked[0].id == new.id
    out = render_pinned([old, new], None, max_entries=1)
    assert old.id in out.split("not shown (pin cap)")[1]


def _e(i, statement="Never do X.", source="agent"):
    return Entry(id=f"C-{i:04d}", type="constraint", statement=statement, provenance=Provenance(source=source))


def test_omitted_entries_are_named_not_counted():
    entries = [_e(i, f"Rule number {i} " + "x" * 300) for i in range(1, 9)]
    text = render_pinned(entries, max_entries=3)
    assert "5 not shown (pin cap)" in text
    tail = text.split("not shown")[1]
    omitted = [e.id for e in entries if f"**{e.id}**" not in text]
    assert len(omitted) == 5 and all(i in tail for i in omitted)


def test_nothing_omitted_no_tail():
    assert "not shown" not in render_pinned([_e(1)])


def test_unverified_user_entry_is_marked_but_still_pinned():
    e = _e(1, "Never touch billing.", source="user")
    e.evidence_unverified = True
    text = render_pinned([e])
    assert "**C-0001**" in text and "[unverified" in text


def test_confirmed_constraint_joins_the_hard_tier(store):
    for i in range(4):
        make_entry(store, type="decision", statement=f"Filler decision {i}. " + "x" * 200)
    c = make_entry(store, type="constraint", statement="Never edit vendored code.", source="agent", confirmed=False)
    assert "Never edit vendored code." not in render_pinned(store.active_entries(), None, max_entries=1)
    assert store.confirm(c.id, by="user")
    assert "Never edit vendored code." in render_pinned(store.active_entries(), None, max_entries=1)


def _long_rules(store, n=40):
    for i in range(n):
        make_entry(store, type="constraint", statement=f"Never touch module m{i:02d} without asking. " + "y" * 200,
                   rationale="r" * 120, evidence=f"never touch m{i:02d}")
    return store.active_entries()


def test_hard_tier_over_the_context_limit_is_cut_by_whole_lines_and_named(store):
    """Before: the hard tier was exempt from every cap, so 40 long user rules rendered past 10,000 chars and the
    transport cut them mid-line, losing the last rules and the tail without a trace."""
    entries = _long_rules(store)
    text, omitted = render_pinned_ex(entries, None, 25, 10000)
    assert len(text) <= 10000
    assert text.rstrip().splitlines()[-1].startswith(f"{len(omitted)} user rules not shown")
    for e in entries:
        assert f"**{e.id}**" in text or e.id in omitted
    assert hard_overflow(omitted, entries) == omitted
    # hard lines are shortened before any is dropped: no rationale or quote survives in the short form
    assert "user said:" not in text and "r" * 120 not in text


def test_short_form_keeps_every_rule_when_it_fits(store):
    entries = _long_rules(store, 30)   # ~13k chars in full form, ~8k short
    text, omitted = render_pinned_ex(entries, None, 25, 10000)
    assert omitted == [] and all(f"**{e.id}**" in text for e in entries) and len(text) <= 10000


def test_under_the_limit_nothing_changes(store):
    for i in range(5):
        make_entry(store, type="constraint", statement=f"Never touch module {i}.", rationale="because", evidence="x y z")
    text = render_pinned(store.active_entries(), None)
    assert text.count("user said:") == 5 and "because" in text and "not shown" not in text


def test_soft_entries_go_before_hard_ones(store):
    entries = _long_rules(store, 30)
    for i in range(10):
        make_entry(store, type="premise", statement=f"Premise {i}. " + "z" * 150, source="agent", confirmed=False)
    text, omitted = render_pinned_ex(store.active_entries(), None, 25, 10000, emit_cap=6000)
    assert len(text) <= 6000
    hard = hard_overflow(omitted, store.active_entries())
    assert all(i.startswith("P-") for i in omitted if i not in hard)
    assert {i for i in omitted if i.startswith("P-")} == {e.id for e in store.active_entries() if e.type == "premise"}


def test_one_long_user_rule_does_not_cost_the_whole_tier(store):
    """Review: the trim loop dropped from the end, so a 9.7k rule ranked first evicted all 30 rules after it."""
    make_entry(store, type="constraint", statement="Never do the long thing. " + "w " * 4800)
    for i in range(30):
        make_entry(store, type="constraint", statement=f"Never touch module {i}.")
    entries = store.active_entries()
    text, omitted = render_pinned_ex(entries, None, 25, 10000)
    assert len(text) <= 10000 and omitted == ["C-0001"]
    assert all(f"**C-{i:04d}**" in text for i in range(2, 32))


def test_soft_lines_go_before_hard_lines_lose_their_scope(store):
    """Review: with default caps, scoped user rules lost '(scope: …)' while agent entries kept full lines."""
    for i in range(3):
        make_entry(store, type="constraint", statement=f"Never edit generated files {i}.", scope={"paths": [f"src/gen{i}/"]})
    for i in range(60):
        make_entry(store, type="decision", statement=f"Agent decision {i}. " + "q" * 200, source="agent", confirmed=False)
    text, omitted = render_pinned_ex(store.active_entries(), None, 25, 10000)
    assert len(text) <= 10000 and all(f"(scope: src/gen{i}/)" in text for i in range(3))
    assert hard_overflow(omitted, store.active_entries()) == []


def test_emit_cap_is_a_ceiling_even_when_tiny(store):
    for i in range(5):
        make_entry(store, type="constraint", statement=f"Never touch module {i}.")
    assert len(render_pinned(store.active_entries(), None, emit_cap=50)) <= 50
