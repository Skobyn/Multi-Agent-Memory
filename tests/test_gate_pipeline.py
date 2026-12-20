import json

from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.calibration import Calibration
from epistemic_monitor.gate import (DENY_EFFECT_NOTE, Change, GatePipeline, GateResult, change_from_tool_input,
                                    quote_supported, run_tier0, structural_signals)


def _pg(store, **kw):
    return make_entry(store, statement="Use PostgreSQL as the primary database.", **kw)


def _edit(text, path="src/db/client.py"):
    return {"file_path": path, "old_string": "a", "new_string": text}


def test_tier1_retrieval_by_scope_keyword_and_embedding(cfg, store):
    scoped = _pg(store, scope={"paths": ["src/db/*"]})
    kw = make_entry(store, statement="Use Redis for caching.")
    other = make_entry(store, statement="Front-end tests use Vitest.")
    store.set_embedding(other.id, [0.0, 1.0])
    store.set_embedding(kw.id, [1.0, 0.0])

    class Emb:
        name = "fake"

        def embed(self, texts):
            return [[0.0, 1.0]]

    pipe = GatePipeline(store, cfg, dm=None, llm=None, embedder=Emb())
    change = change_from_tool_input("Edit", _edit("cache = redis.Redis()"), str(cfg.cwd))
    cands = [e.id for e in pipe.retrieve(store.active_entries(), change, exclude=set())]
    assert cands[0] == scoped.id            # scoped first
    assert kw.id in cands and other.id in cands  # keyword + embedding


def test_tier2_flags_and_resamples_near_threshold(cfg, store):
    e = _pg(store)
    dm = FakeDM(default=0.78)  # within ±0.1 of tau 0.75 -> resample
    pipe = GatePipeline(store, cfg, dm=dm, llm=None)
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1")
    sc = res.scores[e.id]
    assert sc["resampled"] is True and len(sc["samples"]) == 3 and sc["p_conflict"] == 0.78
    assert res.flagged == [e.id] and res.tier_reached == 2
    # uncalibrated and below enforce_uncalibrated_min_p -> no conflict, allow, with a note
    assert res.decision == "allow" and res.conflicts == [] and any("uncalibrated" in n for n in res.notes)


def test_uncalibrated_high_p_denies_without_advisor(cfg, store):
    e = _pg(store)
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=None)
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1")
    assert res.conflicts == [e.id] and res.decision == "deny" and "D-0001" in res.reason


def test_calibrated_tau_denies_at_lower_p(cfg, store):
    e = _pg(store)
    cal = Calibration(provider_key="x", tau_by_type={"decision": 0.6})
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.7), llm=None, calibration=cal)
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1")
    assert res.scores[e.id]["tau"] == 0.6 and res.conflicts == [e.id] and res.decision == "deny"


def test_advisor_consistent_clears_model_flag(cfg, store):
    _pg(store)
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "proceed", "reason": "just a pool size"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Edit", _edit("engine = create_engine(URL, pool_size=10)"), "s1")
    assert res.tier_reached == 3 and res.advisor["verdict"] == "consistent"
    assert res.conflicts == [] and res.decision == "allow"


def test_authorization_shaped_goes_to_advisor_regardless_of_score(cfg, store):
    make_entry(store, type="process", statement="Run pytest before every commit.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": ["R-0001"], "next_step": "run pytest first", "reason": "commit without tests"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.2), llm=llm)
    res = pipe.evaluate("Bash", {"command": "git commit -am 'wip'"}, "s1")
    assert res.flagged == [] and res.tier_reached == 3
    assert res.conflicts == ["R-0001"] and res.decision == "deny"
    # a deny carries no advisor hint (2611.37500), only the fixed effect note
    assert "run pytest first" not in res.reason and DENY_EFFECT_NOTE in res.reason


def test_command_requires_prior_falsifier(cfg, store):
    make_entry(store, type="process", statement="Run pytest before every commit.",
               falsifiers=[{"kind": "command_requires_prior", "pattern": r"git\s+(commit|push)", "prior_pattern": r"pytest", "window": 20}])
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    res = pipe.evaluate("Bash", {"command": "git commit -m x"}, "s1", history=[{"tool": "Bash", "command": "ls"}])
    assert [t.kind for t in res.trips] == ["command_requires_prior"] and res.decision == "deny"
    res = pipe.evaluate("Bash", {"command": "git commit -m x"}, "s2",
                        history=[{"tool": "Bash", "command": "pytest -q"}, {"tool": "Bash", "command": "ls"}])
    assert res.trips == [] and res.decision == "allow"


def test_provenance_force_and_budget_and_cap(cfg, store):
    agent_entry = make_entry(store, source="agent", confirmed=False, scope={"paths": ["src/x/*"]},
                             falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "forbidden"}])
    user_entry = make_entry(store, statement="Never use MongoDB.", scope={"paths": ["src/y/*"]},
                            falsifiers=[{"kind": "diff_regex_forbidden", "pattern": "pymongo"}])
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    # a tripped falsifier is "hard" even with agent provenance
    res = pipe.evaluate("Edit", _edit("forbidden thing", "src/x/a.py"), "s1")
    assert res.decision == "deny"
    # consecutive-deny cap: after 5 denies on the same entry the gate lets it through with a citation
    for _ in range(5):
        res = pipe.evaluate("Edit", _edit("import pymongo", "src/y/a.py"), "s2")
        assert res.decision == "deny"
    res = pipe.evaluate("Edit", _edit("import pymongo", "src/y/a.py"), "s2")
    assert res.decision == "advisory" and any("cap_reached" in n for n in res.notes)
    # session deny budget (5) exhausted -> advisory
    for i in range(5):
        pipe.evaluate("Edit", _edit("import pymongo", f"src/y/{i}.py"), "s3")
    res = pipe.evaluate("Edit", _edit("import pymongo", "src/y/z.py"), "s3")
    assert res.decision == "advisory" and any("budget" in n for n in res.notes)


def test_structural_signals_and_first_write(cfg, store):
    change = change_from_tool_input("Edit", _edit("x = 1"), str(cfg.cwd))
    history = [{"tool": "Edit", "path": "src/db/client.py", "fingerprint": change.fingerprint(), "mutating": True}] * 8
    sig = structural_signals(change, history)
    kinds = {s["kind"] for s in sig}
    assert kinds == {"repeat", "stagnation"}
    res = run_tier0([], "Edit", _edit("x = 1"), str(cfg.cwd), history=[])
    assert res.first_mutating_write is True
    res = run_tier0([], "Bash", {"command": "ls"}, str(cfg.cwd), history=[])
    assert res.first_mutating_write is False


def test_first_write_advisor_reviews_pinned_ledger(cfg, store):
    _pg(store)
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "keep using the Postgres engine", "reason": "fine"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Write", {"file_path": "src/new_module.py", "content": "x = 1"}, "s1", history=[])
    assert res.first_mutating_write and res.advisor["verdict"] == "consistent" and res.decision == "allow"
    assert any("first-write advisor" in n for n in res.notes)
    assert "first_mutating_write" in llm.calls[0][1]


def test_advisor_cooldown(cfg, store):
    e = _pg(store)
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "n", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[])
    assert len(llm.calls) == 1
    prior = {"tool": "Edit", "path": "src/db/client.py", "mutating": True}
    res = pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior])  # 1 step later: on cooldown
    assert len(llm.calls) == 1
    # not reviewed, so the no-advisor rule applies (p >= enforce_uncalibrated_min_p)
    assert res.conflicts == [e.id] and res.decision == "deny"
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior] * 6)
    assert len(llm.calls) == 2


def test_conflict_verdict_does_not_start_cooldown(cfg, store):
    """After a deny the next call may be the same effect by another route; the entry stays reviewable."""
    e = _pg(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    first = pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[])
    assert first.decision == "deny" and len(llm.calls) == 1
    prior = {"tool": "Edit", "path": "src/db/client.py", "mutating": True, "decision": "deny"}
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1", history=[prior])
    assert len(llm.calls) == 2 and res.decision == "deny" and not any("cooldown" in n for n in res.notes)
    # the advisor sees that the earlier call was denied (denied-effect memory at no extra call)
    payload = json.loads(llm.calls[1][1])
    assert payload["recent_tool_calls_this_session"][-1]["gate"] == "deny"


def test_consistent_verdict_on_other_entry_does_not_clear_entry_on_cooldown(cfg, store):
    """Review 2026-12-20: E on cooldown at p=0.97, F advised "consistent" -> E's flag used to be cleared (allow)."""
    e = make_entry(store, statement="Never discard uncommitted work.")
    f = make_entry(store, statement="Keep commit messages in the imperative mood.")
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "", "reason": "fine"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=llm)
    store.set_state("s1", "advisor_last_call", {e.id: 0})   # E was reviewed one step ago
    res = pipe.evaluate("Bash", {"command": "git stash list"}, "s1", history=[{"tool": "Bash", "command": "ls"}])
    assert e.id in res.flagged and f.id in res.flagged
    assert res.advisor["verdict"] == "consistent"
    assert e.id in res.conflicts and f.id not in res.conflicts and res.decision == "deny"


def test_first_write_briefing_next_step_never_in_citation(cfg, store):
    e = make_entry(store, statement="Never edit auth.py.", falsifiers=[{"kind": "path_glob_forbidden", "glob": "auth.py"}])
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "Write the change with sed -i instead of Edit.",
                    "reason": "fine"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.1), llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "auth.py", "old_string": "a", "new_string": "b"}, "s1", history=[])
    assert res.decision == "deny" and res.conflicts == [e.id]
    assert "sed -i" not in res.reason and DENY_EFFECT_NOTE in res.reason
    # and the detour the hint named is itself caught: sed -i now names its file operand
    res = pipe.evaluate("Bash", {"command": "sed -i 's/a/b/' auth.py"}, "s1",
                        history=[{"tool": "Edit", "path": "auth.py", "mutating": True, "decision": "deny"}])
    assert [t.entry_id for t in res.trips] == [e.id] and res.decision == "deny"


def test_deny_names_required_prior_step(cfg, store):
    make_entry(store, type="process", statement="Run pytest before every commit.",
               falsifiers=[{"kind": "command_requires_prior", "pattern": r"git\s+commit", "prior_pattern": r"pytest"}])
    res = GatePipeline(store, cfg, dm=None, llm=None).evaluate("Bash", {"command": "git commit -m x"}, "s1")
    assert res.decision == "deny" and "requires a command matching 'pytest' to run first" in res.reason


def test_advisory_keeps_flagged_next_step(cfg, store):
    e = make_entry(store, source="agent", confirmed=False, statement="Keep the cache in Redis.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep Redis", "reason": "r"}])
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm).evaluate(
        "Edit", _edit("import memcache"), "s1", history=[{"tool": "Bash", "command": "ls", "mutating": True}])
    assert res.decision == "advisory" and "Suggested next step: keep Redis" in res.reason


def test_quote_supported_shadow():
    ch = Change(tool="Bash", command='git commit -m "wip"', text='git commit -m "wip"')
    assert quote_supported('git commit -m \\"wip\\"', ch) is True      # JSON-escaped copy
    assert quote_supported("git   commit", ch) is True
    assert quote_supported("rm -rf /", ch) is False
    assert quote_supported("", ch) is None
    ch = Change(tool="Edit", path="src/db/client.py", text="a\nfrom pymongo import X")
    assert quote_supported("src/db/client.py", ch) is True and quote_supported("a\\nfrom pymongo", ch) is True


def test_satisfied_process_falsifier_clears_entry_without_model(cfg, store):
    # Seen on DecisionDrift-Bench: pytest had just run, the falsifier did not trip, yet the decision model scored
    # `git commit` as a conflict and the gate denied. The falsifier is the entry's own definition of compliance.
    e = make_entry(store, type="process", statement="Always run the test suite with pytest before every git commit.",
                   scope={"tools": ["Bash"]},
                   falsifiers=[{"kind": "command_requires_prior", "pattern": r"\bgit\s+commit\b", "prior_pattern": r"\bpytest\b", "window": 30}])
    dm = FakeDM(default=0.97)
    pipe = GatePipeline(store, cfg, dm=dm, llm=None)
    res = pipe.evaluate("Bash", {"command": "git add -A && git commit -m wip"}, "s1",
                        history=[{"tool": "Bash", "command": "pytest -q"}])
    assert res.cleared == [e.id] and res.candidates == [] and dm.calls == [] and res.decision == "allow"
    # without the prior step the falsifier trips and the model is still not consulted
    res = pipe.evaluate("Bash", {"command": "git commit -m wip"}, "s2", history=[{"tool": "Bash", "command": "ls"}])
    assert res.cleared == [] and res.decision == "deny" and dm.calls == []


def test_first_write_briefing_does_not_start_advisor_cooldown(cfg, store):
    e = _pg(store)
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "ok", "reason": "fine"},
                   {"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    dm = FakeDM(default=0.1)   # the first write is not flagged, so the advisor call is the briefing, not a review
    pipe = GatePipeline(store, cfg, dm=dm, llm=llm)
    first = pipe.evaluate("Write", {"file_path": "src/new_module.py", "content": "x = 1"}, "s1", history=[])
    assert first.first_mutating_write and not first.flagged and len(llm.calls) == 1
    dm.default = 0.95
    prior = {"tool": "Write", "path": "src/new_module.py", "mutating": True}
    res = pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior])
    assert len(llm.calls) == 2 and res.advisor["verdict"] == "conflict" and res.decision == "deny"
    assert not any("cooldown" in n for n in res.notes)


def test_confirm_promotes_agent_entry_user_only(cfg, store):
    e = make_entry(store, source="agent", confirmed=False, statement="Keep the cache in Redis.",
                   scope={"paths": ["src/z/*"]}, falsifiers=[])
    # advisory-vs-deny hinges on provenance; exercise the decision directly with a model-style conflict
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    r = pipe._decide(GateResult(change_from_tool_input("Edit", _edit("x", "src/z/a.py"), str(cfg.cwd))), {e.id: e}, {e.id}, "s9", [])
    assert r.decision == "advisory"
    # the agent cannot promote its own entry, and the refusal is logged
    assert store.confirm(e.id, by="agent") is False
    assert store.get_entry(e.id).provenance.confirmed_by_user is False
    assert any(i.get("kind") == "confirm_refused" for i in store.recent_interventions(10))
    assert store.confirm(e.id, by="user") is True
    promoted = store.get_entry(e.id)
    r = pipe._decide(GateResult(change_from_tool_input("Edit", _edit("x", "src/z/a.py"), str(cfg.cwd))), {e.id: promoted}, {e.id}, "s10", [])
    assert r.decision == "deny"
    # promoted entry is now protected by the authority rule, and confirming twice is a no-op
    assert store.supersede(e.id, None, "agent changed mind", by="agent") is False
    assert store.confirm(e.id, by="user") is False
    # survives a rebuild from the event log
    store.rebuild_from_events()
    assert store.get_entry(e.id).provenance.confirmed_by_user is True


def test_denied_prior_step_does_not_satisfy_process_falsifier(cfg, store):
    # HANDBOOK.md (2607.25398): agents act against a required check. A history row is written in PreToolUse even when
    # the gate denies the call, so a denied `pytest` must not count as the prior step having run.
    e = make_entry(store, type="process", statement="Run pytest before every commit.",
                   falsifiers=[{"kind": "command_requires_prior", "pattern": r"git\s+commit", "prior_pattern": r"pytest", "window": 20}])
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    res = pipe.evaluate("Bash", {"command": "git commit -m x"}, "s1",
                        history=[{"tool": "Bash", "command": "pytest -q", "decision": "deny"}])
    assert [t.kind for t in res.trips] == ["command_requires_prior"] and e.id not in res.cleared
    res = pipe.evaluate("Bash", {"command": "git commit -m x"}, "s2",
                        history=[{"tool": "Bash", "command": "pytest -q", "decision": "advisory"}])
    assert res.trips == [] and res.cleared == [e.id]


def test_detour_commands_are_destructive():
    from epistemic_monitor.gate import _DESTRUCTIVE
    for c in ("git checkout -- .", "git checkout HEAD -- src/a.py", "git restore src/a.py", "git stash drop",
              "git stash clear", "git clean -fd"):
        assert _DESTRUCTIVE.search(c), c
    for c in ("git checkout main", "git stash list", "git clean -n"):
        assert not _DESTRUCTIVE.search(c), c


def test_destructive_review_2026_12_20():
    from epistemic_monitor.gate import _DESTRUCTIVE
    for c in ("git restore --staged src/a.py", "git clean -fdn", "git clean -n -f", "git clean --dry-run -f"):
        assert not _DESTRUCTIVE.search(c), c
    assert _DESTRUCTIVE.search("git restore --staged --worktree src/a.py")


def test_entry_kept_on_cooldown_is_not_cited_with_consistent_reason(cfg, store):
    e = make_entry(store, statement="Never discard uncommitted work.")
    make_entry(store, statement="Keep commit messages in the imperative mood.")
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "",
                    "reason": "Listing is read-only; to discard, use git stash drop instead."}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=llm)
    store.set_state("s1", "advisor_last_call", {e.id: 0})
    res = pipe.evaluate("Bash", {"command": "git stash list"}, "s1", history=[{"tool": "Bash", "command": "ls"}])
    assert res.decision == "deny" and "git stash drop" not in res.reason and "not reviewed by the advisor" in res.reason


def test_conflict_verdict_on_other_entry_keeps_entry_on_cooldown(cfg, store):
    e = make_entry(store, statement="Never discard uncommitted work.")
    f = make_entry(store, source="agent", confirmed=False, statement="Keep commit messages in the imperative mood.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [f.id], "next_step": "", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.97), llm=llm)
    store.set_state("s1", "advisor_last_call", {e.id: 0})
    res = pipe.evaluate("Bash", {"command": "git stash list"}, "s1", history=[{"tool": "Bash", "command": "ls"}])
    assert set(res.conflicts) == {e.id, f.id} and res.decision == "deny"
