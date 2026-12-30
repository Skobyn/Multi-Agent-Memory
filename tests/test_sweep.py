"""Sweep: user rules beyond the six candidate slots are asked about in one extra request."""
import time

import pytest
from fakes import FakeDM, FakeLLM
from helpers import make_entry

from epistemic_monitor.calibration import Calibration
from epistemic_monitor.gate import GatePipeline


class SweepDM(FakeDM):
    def __init__(self, sweep, by_id=None, default=0.1, delay=0.0):
        super().__init__(by_id, default)
        self.sweep_p, self.delay, self.swept = sweep, delay, []

    def nouls(self, instructions, state, criteria):
        if list(instructions) == ["q"]:   # a hit asked again on its own
            return {"q": self.by_id.get(state["decision"]["id"], self.default)}
        self.swept.append(sorted(instructions))
        time.sleep(self.delay)
        if isinstance(self.sweep_p, Exception):
            raise self.sweep_p
        return {k: self.sweep_p.get(k, 0.0) for k in instructions}


def fill(store, n=6):
    """n newer user constraints that take every slot; the first entry made is the one left out."""
    for i in range(n):
        make_entry(store, type="constraint", statement=f"Rule zq{i} applies.", valid_from=f"2027-01-0{i + 1}T00:00:00Z")


def target(store, **kw):
    kw.setdefault("statement", "Dates are UTC.")
    return make_entry(store, valid_from="2026-01-01T00:00:00Z", **kw)


EDIT = {"file_path": "a.py", "old_string": "a", "new_string": "datetime.now()"}


def run(store, cfg, dm, llm=None, tool="Edit", ti=None, **kw):
    cfg.values["gate"]["first_write_advisor"] = False
    return GatePipeline(store, cfg, dm=dm, llm=llm, **kw).evaluate(tool, ti or EDIT, "s1")


def test_left_out_rule_is_found_scored_alone_and_denied(cfg, store):
    e = target(store)
    fill(store)
    res = run(store, cfg, SweepDM({e.id: 0.97}, {e.id: 0.95}))
    assert e.id not in res.candidates and res.conflicts == [e.id] and res.decision == "deny" and "0.95" in res.reason
    assert e.id not in res.scores and res.max_p_conflict == 0.1   # stays out of the calibration data
    assert res.to_dict()["sweep"]["joined"][e.id]["sweep_p"] == 0.97


def test_no_request_when_every_rule_has_a_slot(cfg, store):
    fill(store)
    dm = SweepDM({})
    res = run(store, cfg, dm)
    assert dm.swept == [] and res.sweep == {}


@pytest.mark.parametrize("sweep,alone", [(0.99, 0.5), (0.99, 0.85), (0.89, 0.99)])
def test_both_scores_must_reach_the_bar_even_when_calibrated(cfg, store, sweep, alone):
    e = target(store)
    fill(store)
    res = run(store, cfg, SweepDM({e.id: sweep}, {e.id: alone}),
              calibration=Calibration(provider_key="x", tau_by_type={"decision": 0.6, "constraint": 0.6}))
    assert res.flagged == [] and res.decision == "allow"


@pytest.mark.parametrize("fail", [RuntimeError("HTTP 400"), KeyError("answers")])
def test_a_failed_sweep_changes_nothing(cfg, store, fail):
    e = target(store)
    fill(store)
    res = run(store, cfg, SweepDM(fail, {e.id: 0.99}))
    assert res.decision == "allow" and len(res.scores) == 6 and res.sweep["error"]


def test_slow_sweep_stays_inside_the_tier2_budget(cfg, store):
    e = target(store)
    fill(store)
    cfg.values["gate"]["tier2_time_budget_s"] = 0.3
    t0 = time.monotonic()
    res = run(store, cfg, SweepDM({e.id: 0.99}, {e.id: 0.99}, delay=1.0))
    assert time.monotonic() - t0 < 0.8 and res.decision == "allow" and res.sweep["error"] == "timeout"


def test_only_user_rules_in_scope_are_swept(cfg, store):
    good = target(store)
    target(store, source="agent", confirmed=False, statement="Agent plan.")
    target(store, type="process", statement="Run tests first.", scope={"tools": ["Edit"]})
    target(store, type="commitment", statement="Will email later.")
    target(store, statement="Elsewhere.", scope={"paths": ["legacy/*"]})
    target(store, statement="Bash only.", scope={"tools": ["Bash"]})
    tripped = target(store, statement="No now().", falsifiers=[{"kind": "diff_regex_forbidden", "pattern": r"now\(\)"}])
    fill(store)
    dm = SweepDM({})
    res = run(store, cfg, dm)
    assert {i for ids in dm.swept for i in ids} - set(res.candidates) == {good.id}
    assert res.conflicts == [tripped.id]


def test_same_change_is_stopped_once_and_the_budget_is_separate(cfg, store):
    e = target(store)
    fill(store)
    dm = SweepDM({e.id: 0.99}, {e.id: 0.99})
    edits = [{**EDIT, "new_string": f"datetime.now()  # {i}"} for i in (0, 0, 1, 2, 3)]
    assert [run(store, cfg, dm, ti=t).decision for t in edits] == ["deny", "advisory", "deny", "deny", "advisory"]
    assert not store.get_state("s1", "denies") and not store.get_state("s1", "entry_denies")


def test_enforcement_off_only_advises(cfg, store):
    e = target(store)
    fill(store)
    cfg.values["gate"]["enforce"] = False
    assert run(store, cfg, SweepDM({e.id: 0.99}, {e.id: 0.99})).decision == "advisory"


def test_the_advisor_is_neither_asked_nor_affected(cfg, store):
    e = target(store)
    fill(store)
    llm = FakeLLM([{"verdict": "consistent", "entry_ids": [], "next_step": "", "reason": ""}])
    res = run(store, cfg, SweepDM({e.id: 0.99}, {e.id: 0.99}), llm)
    assert llm.calls == [] and res.flagged == [] and res.decision == "deny"
    assert not store.get_state("s1", "advisor_last_call")


def test_rule_retired_meanwhile_is_not_cited(cfg, store, monkeypatch):
    e = target(store)
    fill(store)
    dm = SweepDM({e.id: 0.99}, {e.id: 0.99})
    real = GatePipeline._settle

    def settle(self, *a):
        store.supersede(e.id, None, "changed my mind", by="user", session_id="s1")
        return real(self, *a)
    monkeypatch.setattr(GatePipeline, "_settle", settle)
    assert run(store, cfg, dm).decision == "allow"


def test_never_weaker_than_the_gate_without_it(cfg, tmp_path):
    changed = [_sweep_on_and_off(cfg, tmp_path / str(seed), seed) for seed in range(6)]
    assert any(changed)   # the sweep did something


def _sweep_on_and_off(cfg, tmp_path, seed):
    """Random sessions run twice, sweep on and off: every deny without the sweep is a deny with it, and all state the
    rest of the gate keeps is the same."""
    import copy
    import random

    from epistemic_monitor.store import LedgerStore
    outcomes = []
    for on in (False, True):
        c = copy.copy(cfg)
        c.values = copy.deepcopy(cfg.values)
        c.data_dir = tmp_path / f"d{on}"
        c.ensure_dirs()
        c.values["gate"]["sweep"] = on
        st, rnd = LedgerStore(c), random.Random(seed)
        ids = [make_entry(st, type=rnd.choice(["constraint", "decision", "process"]), statement=f"Rule {w} holds.",
                          source=rnd.choice(["user", "user", "agent"]), confirmed=False).id
               for w in "ab cd ef gh ij kl mn op qr".split()]
        ids += [make_entry(st, type="constraint", statement=f"Limit {w} holds.").id for w in "st uv wx yz".split()]
        hist, seen = [], []
        for step in range(25):
            by = {i: rnd.choice([0.1, 0.1, 0.8, 0.95]) for i in ids}
            verdict = {"verdict": rnd.choice(["consistent", "conflict", "garbage"]), "entry_ids": rnd.sample(ids, 1), "next_step": "", "reason": ""}
            tool, ti = rnd.choice([("Edit", {**EDIT, "new_string": f"x{rnd.randrange(4)}"}), ("Bash", {"command": "rm -rf out"})])
            res = GatePipeline(st, c, dm=SweepDM(by, by), llm=FakeLLM([verdict])).evaluate(tool, ti, "s1", hist)
            hist = (hist + [{"tool": tool, "path": res.change.path, "mutating": True, "decision": "allow"}])[-10:]
            seen.append((res.decision, set(res.conflicts), res.scores.keys(), res.flagged,
                         [st.get_state("s1", k) for k in ("denies", "entry_denies", "advisor_last_call")]))
        st.close()
        outcomes.append(seen)
    for off, on in zip(*outcomes):
        assert (off[0] != "deny" or on[0] == "deny") and off[1] <= on[1] and off[2:] == on[2:]
    return any(off[1] != on[1] for off, on in zip(*outcomes))


def test_join_limit_and_switch(cfg, store):
    ids = [target(store, statement=f"Topic {w}.").id for w in ("one", "two", "three", "four", "five")]
    fill(store)
    dm = SweepDM(dict.fromkeys(ids, 0.99), dict.fromkeys(ids, 0.2))
    assert len(run(store, cfg, dm).sweep["joined"]) == 3
    cfg.values["gate"]["sweep"] = False
    n = len(dm.swept)
    assert run(store, cfg, dm).sweep == {} and len(dm.swept) == n


def test_nouls_maps_answers_back(monkeypatch):
    from epistemic_monitor.decision_model import TypeSafeDecisionModel
    dm = TypeSafeDecisionModel(api_key="")
    monkeypatch.setattr(dm, "ask", lambda st, qs, max_retries=None: ({"answers": {k: {"noul": i / 10} for i, k in enumerate(qs)}}, 1))
    assert dm.nouls({"D-0001": "a", "C-0002": "b"}, {}, {"true": "t", "false": "f"}) == {"D-0001": 0.0, "C-0002": 0.1}


def test_label_of_a_swept_deny_stores_no_scores(cfg, store, monkeypatch, capsys):
    from epistemic_monitor import calibration, cli
    e = target(store)
    fill(store)
    res = run(store, cfg, SweepDM({e.id: 0.99}, {e.id: 0.95}))
    store.log_intervention({"kind": "gate", "tool_use_id": "t1", **res.to_dict()})
    got = []
    monkeypatch.setattr(calibration, "add_label", lambda c, rec: got.append(rec))
    monkeypatch.chdir(cfg.cwd)
    cli.main(["ledger", "label", "t1", "conflict"])
    assert got[0]["scores"] == {}
    cli.main(["ledger", "why", "t1"])
    assert "p=0.95" in capsys.readouterr().out


def test_a_rate_limited_sweep_is_not_retried(monkeypatch):
    import io
    import urllib.error
    from epistemic_monitor import decision_model as d
    calls = []

    def limited(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError("u", 429, "slow down", {"retry-after": "8"}, io.BytesIO(b""))
    monkeypatch.setattr(d.urllib.request, "urlopen", limited)
    with pytest.raises(d.DecisionModelError):
        d.TypeSafeDecisionModel(api_key="").nouls({"a": "b"}, {}, {})
    assert len(calls) == 1
