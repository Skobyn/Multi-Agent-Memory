"""Turns the extractor did not read stay unread (docs/RESEARCH-2026-12-29.md)."""
import json
import re

import pytest
from test_hooks import _logged, _offline, _run

from epistemic_monitor import cli, hooks
from epistemic_monitor.extractor import Extractor, fit_chunks
from epistemic_monitor.llm import Completion, LLMError
from epistemic_monitor.store import LedgerStore
from epistemic_monitor.transcript import KIND_ASSISTANT_TEXT, KIND_USER_TEXT, Turn

WORDS = "alpha bravo carbon delta ember falcon garnet harbor indigo jasper kernel lagoon".split()


class RuleLLM:
    """Records every 'RULE <text>.' line as a user constraint; ``fail(call_number, conversation)`` simulates errors."""

    def __init__(self, fail=lambda n, conv: False):
        self.fail, self.calls = fail, 0

    def complete_json(self, system, user, max_tokens=4096):
        self.calls += 1
        conv = user.split("CONVERSATION TURNS:")[1]
        if self.fail(self.calls, conv):
            raise LLMError("HTTP 529")
        found = re.findall(r"RULE ([^\n.]*\.)", conv)
        return ({"entries": [{"type": "constraint", "statement": m, "source": "user", "evidence": m, "confidence": .9}
                             for m in found], "supersedes": []}, Completion("", 1, "fake", 1, 1))


def rule(i):
    return f"RULE Always route {WORDS[i]} through {WORDS[i]}gate and {WORDS[i]}log only."


def big_rule(i):
    return rule(i) + "\n" + "x" * 20000   # one chunk each


def write(path, rows, mode="w"):
    with open(path, mode) as fh:
        for uuid, role, text in rows:
            fh.write(json.dumps({"type": role, "uuid": uuid, "sessionId": "s1", "message": {"role": role, "content": text}}) + "\n")
    return path


def state(cfg):
    s = LedgerStore(cfg)
    try:
        text = " ".join(e.statement for e in s.active_entries())
        return {w for w in WORDS if f" {w} " in text}, s.get_watermark("s1")
    finally:
        s.close()


def compact(cfg, path):
    _run("pre_compact", {"transcript_path": str(path)}, cfg)
    return _logged(cfg, "capture")[-1]


@pytest.mark.parametrize("cause", ["all_fail", "first_fails", "budget", "no_extractor"])
def test_unread_rules_are_read_at_the_next_compaction(cfg, monkeypatch, tmp_path, cause):
    path = write(tmp_path / "t.jsonl", [(f"u{i}", "user", big_rule(i)) for i in range(3)])
    fail = {"all_fail": lambda n, c: True, "first_fails": lambda n, c: n == 1}.get(cause, lambda n, c: False)
    with monkeypatch.context() as outage:
        _offline(outage, llm=RuleLLM(fail))
        if cause == "budget":
            outage.setattr(hooks, "_extractor_for", lambda c, s, budget: Extractor(s, RuleLLM(), time_budget_s=-1))
        if cause == "no_extractor":
            outage.setattr(hooks, "_extractor_for", lambda *a: None)
        compact(cfg, path)
    assert state(cfg)[1] is None and state(cfg)[0] != set(WORDS[:3])
    _offline(monkeypatch, llm=RuleLLM())
    write(path, [("u3", "user", "carry on please")], "a")
    assert compact(cfg, path)["complete"] is True
    assert state(cfg) == (set(WORDS[:3]), "u3")


def test_session_end_recovers_what_the_last_compaction_missed(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))])
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: True))
    compact(cfg, path)
    good = RuleLLM()
    monkeypatch.setattr(hooks, "make_llm", lambda section: good)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    _run("session_end", {"transcript_path": str(path)}, cfg)
    cli.main(["extract-pending"])
    assert state(cfg) == ({"alpha"}, "u0") and not list(hooks.pending_dir(cfg).glob("*.json"))


def test_partial_run_moves_past_what_was_read_only(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [(f"u{i}", "user", big_rule(i)) for i in range(3)])
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: n == 2))
    assert compact(cfg, path)["complete"] is False
    assert state(cfg)[1] == "u0"
    compact(cfg, path)
    assert state(cfg) == (set(WORDS[:3]), "u2")


def test_early_user_rule_survives_an_oversized_pass(cfg, monkeypatch, tmp_path):
    rows = [("u0", "user", rule(0))] + [(f"a{i}", "assistant", "y" * 20000) for i in range(10)] + [("u1", "user", rule(1))]
    path = write(tmp_path / "t.jsonl", rows)
    llm = RuleLLM()
    _offline(monkeypatch, llm=llm)
    rec = compact(cfg, path)
    assert state(cfg) == ({"alpha", "bravo"}, "u1") and llm.calls <= 6
    assert rec["complete"] is True and rec["extraction"]["agent_turns_skipped"] > 0


def test_user_words_that_do_not_fit_wait_for_the_next_pass(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [(f"u{i}", "user", big_rule(i)) for i in range(9)])
    _offline(monkeypatch, llm=RuleLLM())
    rec = compact(cfg, path)
    assert "3 of 9 chunks not read" in rec["extraction"]["errors"][0] and state(cfg)[1] == "u5"
    compact(cfg, path)
    assert state(cfg) == (set(WORDS[:9]), "u8")


def test_a_chunk_that_always_fails_is_stepped_over_on_the_third_try(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [(f"u{i}", "user", big_rule(i)) for i in range(3)])
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: " alpha " in c))
    for expected in (None, None, "u0"):
        compact(cfg, path)
        assert state(cfg)[1] == expected
    assert _logged(cfg, "extraction_chunk_skipped")[-1]["through"] == "u0"
    assert compact(cfg, path)["complete"] is True and state(cfg)[1] == "u2"


def test_an_outage_never_counts_as_a_bad_chunk(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [(f"u{i}", "user", big_rule(i)) for i in range(3)])
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: True))
    for _ in range(5):
        compact(cfg, path)
    assert state(cfg)[1] is None and not _logged(cfg, "extraction_chunk_skipped")


def test_newer_session_end_replaces_the_older_marker_of_that_session_only(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))])
    _offline(monkeypatch)
    for name in ("s1-end-1", "s10-end-1"):
        hooks.mark_pending(cfg, tmp_path / f"{name}.jsonl.gz", name.split("-")[0])
    _run("session_end", {"transcript_path": str(path)}, cfg)
    left = sorted(p.name for p in hooks.pending_dir(cfg).glob("*.json"))
    assert len(left) == 2 and "s1-end-1.jsonl.gz.json" not in left and "s10-end-1.jsonl.gz.json" in left


def test_fit_chunks_keeps_newest_whole_and_never_reduces_a_pass_that_fits():
    def turn(uuid, kind, n):
        return Turn(uuid=uuid, kind=kind, role="user" if kind == KIND_USER_TEXT else "assistant", text="z" * n)
    turns = [turn("u0", KIND_USER_TEXT, 50)] + [turn(f"a{i}", KIND_ASSISTANT_TEXT, 900) for i in range(5)]
    assert fit_chunks(turns, 1000, 9)[1] == 0
    chunks, skipped = fit_chunks(turns, 1000, 3)
    assert [[t.uuid for t in c] for c in chunks] == [["u0"], ["a3"], ["a4"]] and skipped == 3


# ---- review of the finished diff (2026-12-29): defects it reproduced
def agent(uuid, n=23000):
    return (uuid, "assistant", "y" * n)


def stamped(path, rows, ts, mode="w"):
    write(path, rows, mode)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for row in lines:
        row.setdefault("timestamp", ts)
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def active_ids(cfg):
    s = LedgerStore(cfg)
    try:
        return [e.id for e in s.active_entries()]
    finally:
        s.close()


def record_then_revoke(cfg, path):
    _run("user_prompt_submit", {"prompt": rule(0), "transcript_path": str(path)}, cfg)
    assert active_ids(cfg) == ["C-0001"]
    s = LedgerStore(cfg)
    s.supersede("C-0001", None, "no longer wanted", by="user")
    s.close()


@pytest.mark.parametrize("agent_chunks", [0, 8])
def test_reading_the_old_turn_does_not_revive_a_revoked_rule(cfg, monkeypatch, tmp_path, agent_chunks):
    path = stamped(tmp_path / "t.jsonl", [("u0", "user", rule(0))] + [agent(f"a{i}") for i in range(agent_chunks)],
                   "2026-01-01T00:00:00.000Z")
    _offline(monkeypatch, llm=RuleLLM())
    record_then_revoke(cfg, path)
    compact(cfg, path)
    assert active_ids(cfg) == [] and _logged(cfg, "resurrection_blocked")
    # the user saying it again after revoking it does re-make the rule
    stamped(path, [("u9", "user", rule(0))], "2099-01-01T00:00:00.000Z", "a")
    compact(cfg, path)
    assert active_ids(cfg) == ["C-0002"]


def test_a_growing_transcript_does_not_reset_the_bad_chunk_count(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))] + [agent(f"a{i}") for i in range(8)])
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: " alpha " in c))
    for k in range(3):
        assert state(cfg)[1] is None
        compact(cfg, path)
        write(path, [(f"n{k}", "user", f"next step number {k}")] + [agent(f"b{k}{i}") for i in range(7)], "a")
    assert state(cfg)[1] is not None


def test_an_older_capture_is_not_replayed(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))])
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    _offline(monkeypatch, llm=RuleLLM(lambda n, c: True))
    _run("session_end", {"transcript_path": str(path)}, cfg)
    cli.main(["extract-pending"])
    good = RuleLLM()
    monkeypatch.setattr(hooks, "make_llm", lambda section: good)
    write(path, [("u1", "user", "carry on please")], "a")   # the session was resumed and compacted
    compact(cfg, path)
    calls = good.calls
    cli.main(["extract-pending"])
    assert good.calls == calls and state(cfg)[1] == "u1" and not list(hooks.pending_dir(cfg).glob("*.json"))


def test_a_worker_overtaken_by_a_compaction_does_not_move_the_watermark_back(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))])
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    _offline(monkeypatch)
    _run("session_end", {"transcript_path": str(path)}, cfg)

    class Overtaken(RuleLLM):
        def complete_json(self, *a, **k):
            if not self.calls:
                self.calls = 1
                write(path, [("u1", "user", "carry on please")], "a")
                compact(cfg, path)
            return super().complete_json(*a, **k)
    llm = Overtaken()
    monkeypatch.setattr(hooks, "make_llm", lambda section: llm)
    cli.main(["extract-pending"])
    assert state(cfg)[1] == "u1"


def test_a_reduced_chunk_keeps_the_proposal_a_short_yes_answers():
    a, u = KIND_ASSISTANT_TEXT, KIND_USER_TEXT
    turns = [Turn(uuid="a0", kind=a, role="assistant", text="z" * 900), Turn(uuid="p", kind=a, role="assistant", text="Shall I use PostgreSQL?"),
             Turn(uuid="y", kind=u, role="user", text="yes, do that")]
    turns += [Turn(uuid=f"b{i}", kind=a, role="assistant", text="z" * 900) for i in range(5)]
    chunks, _ = fit_chunks(turns, 1000, 3)
    assert [t.uuid for t in chunks[0]] == ["p", "y"] and len(chunks) == 3


@pytest.mark.parametrize("max_calls", [6, 1, 0])
def test_an_agent_only_pass_still_uses_its_calls(store, max_calls):
    llm = RuleLLM()
    turns = [Turn(uuid=f"a{i}", kind=KIND_ASSISTANT_TEXT, role="assistant", text="z" * 23000) for i in range(8)]
    Extractor(store, llm, max_calls=max_calls).run(turns, "s1")
    assert llm.calls == max(1, max_calls)


def test_interrupted_session_end_keeps_the_older_marker(cfg, monkeypatch, tmp_path):
    path = write(tmp_path / "t.jsonl", [("u0", "user", rule(0))])
    _offline(monkeypatch)
    hooks.mark_pending(cfg, tmp_path / "s1-end-1.jsonl.gz", "s1")

    def killed(*a):
        raise OSError("killed")
    monkeypatch.setattr(hooks, "mark_pending", killed)
    _run("session_end", {"transcript_path": str(path)}, cfg)
    assert len(list(hooks.pending_dir(cfg).glob("*.json"))) == 1
