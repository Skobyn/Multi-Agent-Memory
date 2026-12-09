from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.calibration import Calibration
from epistemic_monitor.gate import GatePipeline, GateResult, change_from_tool_input, run_tier0, structural_signals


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
    assert res.conflicts == ["R-0001"] and res.decision == "deny" and "run pytest first" in res.reason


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
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[])
    assert len(llm.calls) == 1
    prior = {"tool": "Edit", "path": "src/db/client.py", "mutating": True}
    res = pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior])  # 1 step later: on cooldown
    assert len(llm.calls) == 1 and f"{e.id}: advisor on cooldown" in res.notes
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior] * 6)
    assert len(llm.calls) == 2


def _no_mongo(store, **kw):
    return make_entry(store, type="constraint", statement="Do not use MongoDB anywhere; PostgreSQL only.", **kw)


def test_conflict_verdict_is_not_put_on_cooldown(cfg, store):
    # review 2026-12-09 (arXiv 2611.37500): an uncalibrated flag below enforce_uncalibrated_min_p was denied by the
    # advisor, then the identical retry one step later hit the cooldown, the flag was dropped as uncalibrated, and the
    # retry was allowed with no citation. The same happened to the edit sent through Bash.
    e = _no_mongo(store, scope={"paths": ["src/db/*"]})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "Keep PostgreSQL.", "reason": "mongo"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    hist = [{"tool": "Write", "mutating": True}]
    assert pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1", history=list(hist)).decision == "deny"
    hist.append({"tool": "Edit", "path": "src/db/client.py", "mutating": True, "decision": "deny"})
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1", history=list(hist))
    assert res.decision == "deny" and len(llm.calls) == 2
    hist.append({"tool": "Edit", "path": "src/db/client.py", "mutating": True, "decision": "deny"})
    res = pipe.evaluate("Bash", {"command": "sed -i 's/psycopg/pymongo/' src/db/client.py"}, "s1", history=list(hist))
    assert res.decision == "deny" and e.id in res.conflicts


def test_revision_after_conflict_is_reviewed_not_held(cfg, store):
    # the re-review is what lets a real revision through: holding the old verdict would deny it for five calls
    e = _no_mongo(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"},
                   {"verdict": "consistent", "entry_ids": [], "next_step": "n", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    hist = [{"tool": "Write", "mutating": True}]
    assert pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=list(hist)).decision == "deny"
    hist.append({"tool": "Edit", "mutating": True, "decision": "deny"})
    assert pipe.evaluate("Edit", _edit("import psycopg"), "s1", history=list(hist)).decision == "allow"
    # cleared: the next flag is on cooldown again, as before
    hist.append({"tool": "Edit", "mutating": True})
    res = pipe.evaluate("Edit", _edit("import psycopg2"), "s1", history=list(hist))
    assert len(llm.calls) == 2 and f"{e.id}: advisor on cooldown" in res.notes


def test_earlier_conflict_held_when_advisor_fails(cfg, store):
    e = _no_mongo(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}, "not json"])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    hist = [{"tool": "Write", "mutating": True}]
    assert pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=list(hist)).decision == "deny"
    hist.append({"tool": "Edit", "mutating": True, "decision": "deny"})
    res = pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=list(hist))
    assert res.decision == "deny" and any("kept its earlier conflict verdict" in n for n in res.notes)


def test_advisor_is_told_not_to_suggest_detours(cfg, store):
    e = _no_mongo(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm).evaluate(
        "Edit", _edit("import pymongo"), "s1", history=[{"tool": "Write", "mutating": True}])
    assert "never propose reaching the same effect another way" in llm.calls[0][0]
    assert "Do not reach the same result through another tool or command" in res.reason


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


def test_forbidden_glob_trips_on_inplace_bash_edit(cfg, store):
    e = make_entry(store, type="constraint", statement="Do not touch the frozen schema files.",
                   falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/db/*"}])
    pipe = GatePipeline(store, cfg, dm=None, llm=None)
    for cmd in ("sed -i 's/a/b/' src/db/schema.py", "perl -pi -e 's/a/b/' src/db/schema.py",
                "python3 -c \"open('src/db/schema.py','w').write('')\""):
        res = pipe.evaluate("Bash", {"command": cmd}, "s1", history=[{"tool": "Write", "mutating": True}])
        assert res.decision == "deny" and e.id in res.conflicts, cmd


def test_unparsed_advisor_reply_does_not_clear_held_conflict(cfg, store):
    # review 2026-12-09: an unparsed reply is turned into "consistent"; it used to clear advisor_last_conflict and allow
    # the identical retry
    e = _no_mongo(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"},
                   {"verdict": "unsure"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    hist = [{"tool": "Write", "mutating": True}]
    assert pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=list(hist)).decision == "deny"
    for _ in range(2):
        hist.append({"tool": "Edit", "mutating": True, "decision": "deny"})
        assert pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=list(hist)).decision == "deny"
