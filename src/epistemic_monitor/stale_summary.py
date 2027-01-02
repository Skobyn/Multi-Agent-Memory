"""Withdrawn rules that a compaction summary still states (docs/RESEARCH-2027-01-02.md).

A rule the user revoked just vanishes from the pin, so a summary written from older turns that still states it stands
uncontradicted: agents followed the dead rule in 24 of 24 hand-made cases, and in 0 of 24 with a line saying it was
withdrawn. Listing every revoked rule does harm, though: when the summary did not mention a withdrawn "validate all
arguments", naming it made the agent leave validation out (10 of 10, against 0 of 10). So only a rule that the decision
model finds stated as current in the summary is listed. Without a decision model nothing is.

The section goes into the context after the compaction, and again when that conversation is resumed; never into pinned.md, MEMORY.md, a new session's briefing or a subagent pin.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .audit import entailment_audit
from .extractor import _tokens, one_line
from .schema import Entry, has_negation

STATE_KEY = "withdrawn_asserted"   # session state: ids found by PostCompact, shown by SessionStart[compact] and [resume]
MAX_SCORED = 8
MAX_LISTED = 5


def _when(ts: str | None) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else None


def conversation_start(transcript_path: str | None, max_lines: int = 200) -> datetime | None:
    """Time of the first dated row. Not the last SessionStart: a resumed conversation is older than that."""
    if not transcript_path:
        return None
    try:
        with open(Path(transcript_path), encoding="utf-8", errors="replace") as fh:
            for _, line in zip(range(max_lines), fh):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                when = _when(row.get("timestamp")) if isinstance(row, dict) else None
                if when:
                    return when
    except OSError:
        pass
    return None


def _restates(a: str, b: str, jaccard: float = 0.5) -> bool:
    """Loose on purpose: calling a rule withdrawn that still applies is worse than leaving one out."""
    wa, wb = set(_tokens(a)), set(_tokens(b))
    return bool(wa and wb) and has_negation(a) == has_negation(b) and len(wa & wb) / len(wa | wb) >= jaccard


def _clear(store, entries: list[Entry]) -> list[Entry]:
    """Of these, the entries that really are withdrawn: revoked, replaced by nothing that says the same, and not said
    again. Entries waiting for review count as live, since the user has not dropped them."""
    live = {e.id: e for e in store.active_entries() + store.needs_review()}
    out = []
    for e in entries:
        new = live.get(e.superseded_by or "")
        if (e.status in ("superseded", "retired")
                and not (new and has_negation(new.statement) == has_negation(e.statement))
                and not any(_restates(e.statement, x.statement) for x in live.values())
                and not store.get_state("_project", f"restated:{e.id}")):
            out.append(e)
    return out


def candidates(store, since: datetime | None) -> list[Entry]:
    """Rules the user withdrew while this conversation was running, newest first. A rule withdrawn before it began cannot
    be in the summary as an old rule: if the summary states it, the user probably said it again."""
    if since is None:
        return []
    out = [(when, e) for e in _clear(store, store.revoked_by_user()) if (when := _when(e.valid_to)) and when >= since]
    return [e for _, e in sorted(out, key=lambda x: x[0], reverse=True)][:MAX_SCORED]


def record(store, sid: str, payload: dict[str, Any], summary: str, get_dm, threshold: float, time_budget_s: float) -> dict[str, float]:
    """PostCompact: find the rules to list and leave their ids for SessionStart[compact]. Returns the scores."""
    store.set_state(sid, STATE_KEY, [])   # the previous compaction's answer must not outlive it
    found = candidates(store, conversation_start(payload.get("transcript_path")))
    dm = get_dm() if found and time_budget_s > 0 else None
    if dm is None:
        return {}
    # The audit's own question separates "stated" from "mentioned" or "dropped" best: 11 of 11 and 0 false of 14 on
    # hand-made summaries; "would the reader believe the rule is in force?" had 10 false of 14.
    scores = {k: p for k, p in entailment_audit(found, summary, dm, time_budget_s=time_budget_s).items() if p is not None}
    store.set_state(sid, STATE_KEY, [e.id for e in found if scores.get(e.id, 0.0) >= threshold][:MAX_LISTED])
    return scores


def section(store, sid: str) -> str:
    """The block for the post-compaction context, or "". Status is read again: the user may have acted since."""
    ids = list(store.get_state(sid, STATE_KEY, []) or [])
    if not ids:
        return ""
    rows = []
    for e in _clear(store, [e for e in map(store.get_entry, ids) if e]):
        text = one_line(e.statement)
        rows.append(f"- {e.id}: {text if len(text) <= 200 else text[:199] + '…'}")
    if not rows:
        return ""
    return ("## Withdrawn by the user\nThe summary still states these as rules. They are not requirements any more. "
            "Withdrawing a rule does not require its opposite. A user entry above or a later user message wins; an agent "
            "entry that repeats one of these does not.\n"
            + "\n".join(rows))
