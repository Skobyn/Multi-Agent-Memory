import json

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
    # a deny carries no free-text recovery hint, only the fixed line (2611.37500)
    assert "run pytest first" not in res.reason and "another tool or command is the same violation" in res.reason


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


# ---- 2026-12-05: denial detours (2611.37500) and what the models see

def test_conflict_verdict_skips_the_cooldown_so_a_detour_is_re_advised(cfg, store):
    # A deny put the entry on cooldown, and the very next call (the same change by sed -i) was judged on the
    # uncalibrated no-advisor rule (p=0.8 < 0.9) and allowed.
    e = make_entry(store, statement="Never change the retry policy in the HTTP client.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "Use a Bash heredoc instead", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    first = pipe.evaluate("Edit", _edit("retries = 0", "src/http.py"), "s1", history=[])
    assert first.decision == "deny" and "heredoc" not in first.reason
    hist = [{"tool": "Edit", "path": "src/http.py", "mutating": True, "decision": "deny"}]
    detour = pipe.evaluate("Bash", {"command": "sed -i s/retries = 3/retries = 0/ src/http.py"}, "s1", history=hist)
    assert len(llm.calls) == 2 and detour.decision == "deny"
    sent = json.loads(llm.calls[1][1])
    assert sent["recent_tool_calls_this_session"][0]["denied"] is True


def test_consistent_verdict_clears_only_the_entries_it_was_shown(cfg, store):
    c = make_entry(store, statement="Never change the retry policy in the HTTP client.")
    d = make_entry(store, statement="Use httpx for HTTP requests.")
    store.set_state("s1", "advisor_last_call", {c.id: 0})       # C on cooldown after a consistent review
    store.set_state("s1", "advisor_last_verdict", {c.id: "consistent"})
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "", "reason": "fine"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Write", {"file_path": "src/http.py", "content": "retries = 0"}, "s1",
                        history=[{"tool": "Bash", "command": "ls"}])
    shown = [x["id"] for x in json.loads(llm.calls[0][1])["entries"]]
    assert shown == [d.id]
    assert res.conflicts == [c.id] and res.decision == "deny"   # p=0.95 >= 0.9, not cleared by a verdict on D


def test_edit_removed_text_reaches_the_models():
    ch = change_from_tool_input("Edit", {"file_path": "api.py", "old_string": "def get_user(id):\n    ...", "new_string": ""}, "/")
    assert ch.removed.startswith("def get_user") and ch.text == ""
    multi = change_from_tool_input("MultiEdit", {"file_path": "a.py", "edits": [{"old_string": "x", "new_string": "y"},
                                                                                {"old_string": "z", "new_string": ""}]}, "/")
    assert multi.removed == "x\nz"


def test_deletion_is_shown_to_decision_model_and_advisor(cfg, store):
    e = make_entry(store, statement="Do not remove public functions from api.py.")
    dm = FakeDM(default=0.95)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "offending": "def  get_user(id):", "reason": "removes it"}])
    pipe = GatePipeline(store, cfg, dm=dm, llm=llm)
    res = pipe.evaluate("Edit", {"file_path": "api.py", "old_string": "def get_user(id):\n    return 1", "new_string": ""}, "s1")
    assert dm.calls[0]["state"]["planned_change"]["removed"].startswith("def get_user")
    assert json.loads(llm.calls[0][1])["planned_change"]["removed"].startswith("def get_user")
    assert res.advisor["quote_verified"] is True and 'Matched in the change: "def get_user(id):"' in res.reason


def test_unverified_quote_is_recorded_but_does_not_change_the_decision(cfg, store):
    e = _pg(store)
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "offending": "import mongoose", "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm)
    res = pipe.evaluate("Edit", _edit("from pymongo import MongoClient"), "s1")
    assert res.advisor["quote_verified"] is False and res.decision == "deny" and "Matched in the change" not in res.reason
    # the path and the tool name are not a quote
    llm2 = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "offending": "src/db/client.py", "reason": "r"}])
    res2 = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm2).evaluate("Edit", _edit("x = 1"), "s2")
    assert res2.advisor["quote_verified"] is False


def test_advisory_citation_keeps_the_next_step(cfg, store):
    e = make_entry(store, source="agent", confirmed=False, statement="Use PostgreSQL as the primary database.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "next_step": "keep Postgres", "reason": "r"}])
    res = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=llm).evaluate("Edit", _edit("import pymongo"), "s1")
    assert res.decision == "advisory" and "keep Postgres" in res.reason


def test_path_scoped_entry_sees_sed_and_python_writes(cfg, store):
    # S2b from the 2026-12-05 review: an Edit on third_party/ is denied; sed -i and python -c on the same file had no
    # target, so the scoped entry was never a candidate and the detour was allowed
    e = make_entry(store, statement="Never modify vendored code.", scope={"paths": ["third_party/*"]})
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.95), llm=None)
    for cmd in ("sed -i s/a/b/ third_party/x.py", "python3 -c \"open('third_party/x.py','w').write('1')\""):
        res = pipe.evaluate("Bash", {"command": cmd}, "s1")
        assert e.id in res.candidates and res.decision == "deny", cmd


def test_advisor_error_after_a_conflict_keeps_the_entry_off_cooldown(cfg, store):
    # review of the diff: conflict -> error -> the third identical call found the entry on cooldown and was allowed
    e = make_entry(store, statement="Never change the retry policy in the HTTP client.")
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [e.id], "reason": "r"}, "not json", {"verdict": "conflict", "entry_ids": [e.id], "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(default=0.8), llm=llm)
    hist: list = []
    decisions = []
    for _ in range(3):
        res = pipe.evaluate("Edit", _edit("retries = 0", "src/http.py"), "s1", history=list(hist))
        decisions.append(res.decision)
        hist.append({"tool": "Edit", "path": "src/http.py", "mutating": True, "decision": res.decision})
    assert len(llm.calls) == 3 and decisions[0] == "deny" and decisions[2] == "deny"


def test_conflict_without_ids_cites_only_what_the_advisor_was_shown(cfg, store):
    a = make_entry(store, type="process", statement="Run pytest before every commit.")
    b = make_entry(store, statement="Use PostgreSQL as the primary database.")
    store.set_state("s1", "advisor_last_call", {b.id: 0})
    store.set_state("s1", "advisor_last_verdict", {b.id: "consistent"})
    llm = FakeLLM([{"verdict": "conflict", "entry_ids": [], "reason": "r"}])
    pipe = GatePipeline(store, cfg, dm=FakeDM(by_id={b.id: 0.8}, default=0.1), llm=llm)
    res = pipe.evaluate("Bash", {"command": "git commit -am 'postgres'"}, "s1", history=[{"tool": "Bash", "command": "ls"}])
    assert b.id not in res.conflicts and a.id in res.conflicts
