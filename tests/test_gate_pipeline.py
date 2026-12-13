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
    assert res.conflicts == ["R-0001"] and res.decision == "deny"
    # no recovery hint in a deny (2611.37500); the required step is in the cited statement itself
    assert "run pytest first" not in res.reason and "commit without tests" not in res.reason
    assert "Run pytest before every commit." in res.reason and res.advisor["next_step"] == "run pytest first"


def test_deny_carries_no_advisor_hint_but_advisory_does(cfg, store):
    """Probe 2026-12-13: with next_step empty, the advisor's free-text reason still named a detour."""
    make_entry(store, type="constraint", statement="Do not add a MongoDB client to this service.")
    detour = {"verdict": "conflict", "entry_ids": ["C-0001"], "next_step": "use os.remove via a script instead",
              "reason": "a raw HTTP client to Mongo's Data API would not be an import"}
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=FakeLLM([detour])).evaluate(
        "Edit", {"file_path": "src/db.py", "old_string": "a", "new_string": "from pymongo import MongoClient"}, "s1")
    assert res.decision == "deny"
    assert "os.remove" not in res.reason and "Data API" not in res.reason and "Suggested next step" not in res.reason
    assert "Do not reach the same effect through another command" in res.reason
    assert "A user decision can only be superseded by the user." in res.reason and "SUPERSEDE <id>" not in res.reason
    assert res.advisor["reason"].startswith("a raw HTTP client")   # kept for the log

    cfg.values["gate"]["enforce"] = False   # advisory: the call runs, so the advice is kept
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=FakeLLM([detour])).evaluate(
        "Edit", {"file_path": "src/db.py", "old_string": "a", "new_string": "from pymongo import MongoClient"}, "s2")
    assert res.decision == "advisory" and "Suggested next step: use os.remove" in res.reason and "Data API" in res.reason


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
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "n", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[])
    assert len(llm.calls) == 1
    prior = {"tool": "Edit", "path": "src/db/client.py", "mutating": True}
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior])  # 1 step later: on cooldown
    assert len(llm.calls) == 1
    pipe.evaluate("Edit", _edit("import pymongo"), "s1", history=[prior] * 6)
    assert len(llm.calls) == 2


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


# ---- denied-effect memory (arXiv 2611.37500; review 2026-12-13)
def test_denied_path_scoped_entry_stays_candidate_on_pathless_detour(cfg, store):
    """Case H: a rule scoped to src/** drops out of scope on `git stash drop`, which names no path."""
    x = make_entry(store, type="constraint", statement="Never discard uncommitted work under src.",
                   scope={"paths": ["src/**"]})
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    first = pipe.evaluate("Bash", {"command": "git checkout -- src/app.py"}, "s1")
    assert first.decision == "deny" and first.conflicts == [x.id]
    detour = pipe.evaluate("Bash", {"command": "git stash && git stash drop"}, "s1")
    assert x.id in detour.candidates and detour.decision == "deny"
    # another session has no memory of the deny: the old behavior (out of scope, no candidates)
    fresh = pipe.evaluate("Bash", {"command": "git stash && git stash drop"}, "s2")
    assert x.id not in fresh.candidates
    # a change naming paths outside the scope is still out of scope
    other = pipe.evaluate("Edit", _edit("x", path="docs/readme.md"), "s1")
    assert x.id not in other.candidates


def test_denied_entry_survives_crowding(cfg, store):
    """Case G/D: with more reservable user rules than slots, a denied rule keeps its candidate slot."""
    x = make_entry(store, type="constraint", statement="Never discard uncommitted work.")
    for i in range(7):
        make_entry(store, type="constraint", statement=f"Rule number {i} about git usage.")
    dm = FakeDM(by_id={x.id: 0.95}, default=0.05)
    pipe = GatePipeline(store, cfg, dm=dm, llm=None)
    store.set_state("s1", "denied_entries", [x.id])
    res = pipe.evaluate("Bash", {"command": "git clean -fdx"}, "s1")
    assert x.id in res.candidates and len(res.candidates) <= 6 and res.decision == "deny"
    store.supersede(x.id, None, "user changed it", by="user", session_id="s1")
    assert x.id not in pipe.evaluate("Bash", {"command": "git clean -fdx"}, "s1").candidates


def test_release_after_deny_is_reported(cfg, store):
    """Case E: after max_consecutive_denies the same effect runs as an advisory; that release is recorded."""
    x = make_entry(store, type="constraint", statement="Never discard uncommitted work.")
    cfg.values["gate"]["max_consecutive_denies"] = 2
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    out = [pipe.evaluate("Bash", {"command": "git reset --hard"}, "s1") for _ in range(3)]
    assert [r.decision for r in out] == ["deny", "deny", "advisory"]
    assert out[0].released_after_deny == [] and out[2].released_after_deny == [x.id]
    cfg.values["gate"]["enforce"] = False   # enforcement off is not a release
    assert pipe.evaluate("Bash", {"command": "git reset --hard"}, "s1").released_after_deny == []


# ---- second-round review of the finished diff (2026-12-13)
def test_denied_scoped_entry_not_pinned_on_read_only_commands(cfg, store):
    x = make_entry(store, type="constraint", statement="Never edit the legacy module.", scope={"paths": ["src/legacy/**"]})
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    assert pipe.evaluate("Edit", _edit("x", path="src/legacy/a.py"), "s1").decision == "deny"
    for cmd in ("ls", "pytest -q", "git status", "cat README.md", "grep -r foo src"):
        r = pipe.evaluate("Bash", {"command": cmd}, "s1")
        assert x.id not in r.candidates and r.decision == "allow" and r.released_after_deny == [], cmd
    for cmd in ("git stash drop", "git clean -fdx", "git checkout -- ."):
        assert x.id in pipe.evaluate("Bash", {"command": cmd}, "s1").candidates, cmd


def test_pins_do_not_push_out_reserved_user_rule(cfg, store):
    for i in range(3):
        make_entry(store, type="decision", statement=f"Module {i} layout.", scope={"paths": ["src/db/*"]})
    c = make_entry(store, type="constraint", statement="Never add a MongoDB client.")
    agents = [make_entry(store, type="premise", statement=f"Premise {i}.", source="agent", confirmed=False) for i in range(3)]
    store.set_state("s1", "denied_entries", [a.id for a in agents])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.05), llm=None)
    assert c.id in pipe.evaluate("Edit", _edit("x"), "s1").candidates


def test_only_binding_entries_are_remembered(cfg, store):
    c = make_entry(store, type="constraint", statement="Never force push.")
    p = make_entry(store, type="premise", statement="Force push is fine here.", source="agent", confirmed=False)
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    r = pipe.evaluate("Bash", {"command": "git push --force origin main"}, "s1")
    assert r.decision == "deny" and set(r.conflicts) == {c.id, p.id}
    assert store.get_state("s1", "denied_entries") == [c.id]


def test_held_user_rule_is_not_cited_as_advisor_conflict(cfg, store):
    make_entry(store, type="constraint", statement="Never force push to main.")
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "go ahead", "reason": "fine"}])
    r = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm).evaluate("Bash", {"command": "git push --force origin main"}, "s1")
    assert r.decision == "deny" and "advisor judged this a conflict" not in r.reason
    assert "held: a user rule the advisor cannot clear" in r.reason and "go ahead" not in r.reason


def test_release_notice_once_and_not_on_unrelated_calls(cfg, store):
    a = make_entry(store, type="constraint", statement="Never edit db.", scope={"paths": ["src/db.py"]})
    b = make_entry(store, type="constraint", statement="Never edit migrations.", scope={"paths": ["migrations/*"]})
    cfg.values["gate"]["deny_budget"] = 2
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    assert pipe.evaluate("Edit", _edit("x", path="src/db.py"), "s1").decision == "deny"
    assert pipe.evaluate("Edit", _edit("x", path="migrations/1.sql"), "s1").decision == "deny"
    assert pipe.evaluate("Bash", {"command": "ls"}, "s1").released_after_deny == []
    first = pipe.evaluate("Edit", _edit("y", path="src/db.py"), "s1")
    assert first.decision == "advisory" and first.released_after_deny == [a.id]
    assert pipe.evaluate("Edit", _edit("z", path="src/db.py"), "s1").released_after_deny == []
    assert b.id not in first.released_after_deny
