"""Distance-triggered restatement of the user's standing rules (docs/RESEARCH-2026-12-08.md, idea A).

"I Told You Not To" (2612.09551): a rule about 27k tokens back in a coding agent's input was broken in 33% of runs,
and a rule in the system prompt in 38%. The same rule restated just before the task was broken in under 2%. Pinning
covers a compaction and the gate covers Edit/Write/Bash, but nothing covered a long session with no compaction, or a
rule about a tool the gate does not see (an MCP tool, WebFetch, sending a message).

This runs as a second, synchronous UserPromptSubmit hook (the extractor hook is async, so its output cannot reach
the turn). It imports only config, store and pinning, uses no model, and fires only when the transcript has grown by
``restate.min_growth_bytes`` since the session started, the last compaction, or the last restatement. Only the
user's own verified rules (user-authority constraints and process steps) are restated. Decisions are not, because
those are what a user changes, and repeating the old one would argue with the user's new message.
"""

from __future__ import annotations

import os
import re
from typing import Any

from .config import Config
from .pinning import is_hard
from .schema import Entry
from .store import LedgerStore
from .transcript import own_words, strip_hidden

BASELINE = "restate_baseline_bytes"   # session state: transcript size at the last start, compaction or restatement

# same shape as hooks._SUPERSEDE_RE; kept here so this hook does not import hooks.py (about 90 ms of imports)
_SUPERSEDE_ID_RE = re.compile(r"\bSUPERSEDE\s+([DCPKR]-\d{4,})\s*:", re.IGNORECASE)

HEADER = ("Standing rules from the user, restated because they are far back in context (epistemic monitor). "
          "A newer instruction from the user wins; to change one, the user says `SUPERSEDE <id>: <reason>`.")


def transcript_size(path: Any) -> int | None:
    try:
        return os.stat(str(path)).st_size if path else None
    except OSError:
        return None


def set_baseline(store: LedgerStore, session_id: str, transcript_path: Any) -> None:
    """Called at SessionStart (every source): the briefing or the pin block has just restated the rules."""
    size = transcript_size(transcript_path)
    if size is not None:
        store.set_state(session_id, BASELINE, size)


def restatable(entries: list[Entry], exclude: set[str]) -> list[Entry]:
    """The user's own standing limits: user-authority constraints and process steps whose quote was found in a user
    turn, newest first. An unverified quote is not repeated every 25k tokens as if the user had said it."""
    keep = [e for e in entries if e.status == "active" and is_hard(e) and not e.evidence_unverified
            and e.id not in exclude]
    return sorted(keep, key=lambda e: e.valid_from, reverse=True)


def render_restatement(entries: list[Entry], max_entries: int, max_chars: int) -> tuple[str, list[str]]:
    """(text, ids left out). Its own caps (the pin block exempts hard entries from its caps); omitted ids are named."""
    body: list[str] = []
    omitted: list[str] = []
    used = len(HEADER)
    for e in entries:
        line = f"- {e.id}: {e.statement}"
        if e.provenance.source == "user" and e.evidence:
            line += f' (user said: "{e.evidence[:120]}")'
        if e.scope.paths:
            line += f" (scope: {', '.join(e.scope.paths[:5])})"
        line = " ".join(strip_hidden(line)[0].split())
        if len(body) >= max_entries or used + len(line) + 1 > max_chars:
            omitted.append(e.id)
            continue
        body.append(line)
        used += len(line) + 1
    if not body:
        return "", omitted
    tail = [f"Not shown here (cap): {', '.join(omitted[:30])}{' …' if len(omitted) > 30 else ''}; "
            "they still apply (`/ledger list`)."] if omitted else []
    return "\n".join([HEADER] + body + tail) + "\n", omitted


def restate(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    if not cfg.get("restate", "enabled", True):
        return None
    sid = str(payload.get("session_id") or "unknown")
    size = transcript_size(payload.get("transcript_path"))
    if size is None:
        return None
    base = store.get_state(sid, BASELINE, None)
    if base is None or size < int(base):
        # a session this hook has not seen (SessionStart briefed it) or a replaced transcript: start counting here
        store.set_state(sid, BASELINE, size)
        return None
    growth = size - int(base)
    if growth < int(cfg.get("restate", "min_growth_bytes", 100_000)):
        return None
    prompt = str(payload.get("prompt") or "")
    # the async extractor hook applies this prompt's SUPERSEDE lines; do not restate a rule the user is retiring now
    # only the user's own lines count, as in hooks._apply_supersede_lines: a quoted or fenced SUPERSEDE retires nothing
    exclude = {m.group(1).upper() for m in _SUPERSEDE_ID_RE.finditer(own_words(prompt))}
    entries = restatable(store.active_entries(), exclude)
    text, omitted = render_restatement(entries, int(cfg.get("restate", "max_entries", 8)),
                                       int(cfg.get("restate", "max_chars", 1500)))
    if not text:
        if not exclude:
            store.set_state(sid, BASELINE, size)   # nothing to restate; with a rule just excluded, check again next prompt
        return None
    store.set_state(sid, BASELINE, size)
    store.log_intervention({"kind": "restate", "session_id": sid, "growth_bytes": growth,
                            "ids": [e.id for e in entries if e.id not in omitted], "omitted": omitted})
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text[:10000]}}
