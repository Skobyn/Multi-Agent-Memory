"""Prompts the user took back (docs/RESEARCH-2026-12-27.md).

``/rewind`` and Esc right after sending remove a prompt from the conversation, but the rules extracted from it stayed
in the ledger with user authority and denied what the user asked for next. Claude Code keeps the removed rows in the
transcript as a dead branch: the next prompt gets the same ``parentUuid`` as the one it replaces.

Detection starts from the current prompt's own row, never from the shape of the file alone, and any doubt keeps the
rule enforced: the agent can append rows to the transcript, and a rule lost by mistake is worse than a ghost, which
one ``SUPERSEDE`` line clears. Known miss: a rewind to the first prompt of a session. Claude Code 2.1.358 chains the
new prompt to the old branch there, so it looks like an ordinary next prompt and its rules stay.

Order matters. The replacement prompt often repeats the rule ("never use MongoDB, except in tests"). So it is extracted
with the withdrawn entries hidden, which lets the repeated rule be recorded again, and only when that run has succeeded
are the withdrawn entries suspended.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .schema import Entry, has_negation
from .transcript import KIND_COMPACT_BOUNDARY, rows_to_turns

STATE_IDS = "withdrawn_prompts"       # session state: prompt ids the user took back -> the prompt that replaced them
STATE_NOTICE = "withdrawn_notice"     # session state: lines for the user, delivered at the next Stop
REVOKED_BY = "withdrawn"              # Entry.revoked_by of a suspended user entry


def _read(path: Path, prompt_id: str) -> list[dict[str, Any]] | None:
    """All rows, or None while the current prompt's row is not there yet."""
    rows, seen = [], False
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"uuid"' not in line and '"last-prompt"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
                    seen = seen or (row.get("promptId") == prompt_id and row.get("type") == "user")
    except OSError:
        return None
    return rows if seen else None


def detect(rows: list[dict[str, Any]], prompt_id: str) -> tuple[set[str], bool]:
    """``(ids, confirmed)``: the prompts that ``prompt_id`` replaced (earlier human rows with the same parent, and every
    prompt below them), empty on any ambiguity; and whether Claude Code also marked the move, with an explicit
    ``last-prompt`` row after the prompt. Without the mark it may be a second terminal on the same session: both append
    to one file from the same leaf, and neither took anything back (checked live, 2.1.358)."""
    parent: dict[str, str | None] = {}
    prompts: list[tuple[int, str, str]] = []   # (position, uuid, prompt id) of human text rows
    boundaries: list[int] = []
    marks: list[int] = []
    for i, row in enumerate(rows):
        if row.get("type") == "last-prompt":
            if row.get("explicit") is True:
                marks.append(i)
            continue
        if not row.get("uuid") or row.get("isSidechain"):
            continue
        uid = str(row["uuid"])
        if uid in parent:
            return set(), False   # Claude Code never reuses a uuid
        parent[uid] = str(row["parentUuid"]) if row.get("parentUuid") else None
        for t in rows_to_turns(row):
            if t.kind == KIND_COMPACT_BOUNDARY:
                boundaries.append(i)
            elif t.is_human and row.get("promptId") and not t.text.startswith("[Request interrupted"):
                prompts.append((i, uid, str(row["promptId"])))
    current = [(i, u) for i, u, p in prompts if p == prompt_id]
    if len(current) != 1 or parent[current[0][1]] is None:
        return set(), False
    at, uid = current[0]
    siblings = {u for i, u, _ in prompts if i < at and parent[u] == parent[uid]}
    if not siblings:
        return set(), False
    first = min(i for i, u, _ in prompts if u in siblings)
    # "Summarize from here" and compaction restart the parent chain; rules from before one were not taken back
    if any(first < b < at for b in boundaries):
        return set(), False

    def below(u: str | None) -> bool:
        hops = 0
        while u is not None and hops <= len(parent):
            if u in siblings:
                return True
            u, hops = parent.get(u), hops + 1
        return False

    gone = {p for _, u, p in prompts if below(u)}
    gone -= {p for _, u, p in prompts if not below(u)}   # an id also seen on a live row was not taken back
    following = min((i for i, _, _ in prompts if i > at), default=len(rows))
    return gone, any(at < m < following for m in marks)


def update(store, session_id: str, transcript_path: str | None, prompt_id: str, wait_s: float) -> set[str]:
    """Record the prompts that the current one replaced. Waits for the current prompt's row, which Claude Code writes
    a moment after the hook starts (0.12-0.15 s measured), so call this from an async hook only."""
    path, deadline = Path(transcript_path or ""), time.monotonic() + wait_s
    if not transcript_path or not prompt_id or not path.is_file():
        return set()
    while True:
        rows = _read(path, prompt_id)
        gone, confirmed = detect(rows, prompt_id) if rows is not None else (set(), False)
        if confirmed or (rows is not None and not gone):
            break
        if time.monotonic() >= deadline:
            gone = set()
            break
        time.sleep(0.1)
    known = _state(store, session_id)
    new = gone - set(known)
    if new:
        store.set_state(session_id, STATE_IDS, known | {p: prompt_id for p in new})
        store.log_intervention({"kind": "prompt_withdrawn", "session_id": session_id, "prompts": sorted(new),
                                "replaced_by": prompt_id})
        for ev in store.iter_events():
            if ev.get("event") == "supersede" and ev.get("by") == "user" and ev.get("session_id") == session_id \
                    and ev.get("prompt_id") in new:
                old = store.get_entry(str(ev.get("old")))
                if old is not None and old.status == "superseded":
                    # never undone automatically: a rule must not come back because of how a transcript looks
                    _notice(store, session_id, f"{old.id} (\"{old.statement[:160]}\") was replaced by a message you "
                                               "took back. It is still off; state it again if you want it.")
    return new


def _state(store, session_id: str) -> dict[str, str]:
    """{withdrawn prompt id: id of the prompt that replaced it}"""
    return dict(store.get_state(session_id, STATE_IDS, {}) or {})


def ids(store, session_id: str) -> set[str]:
    return set(_state(store, session_id))


def ghosts(store, session_id: str, read: set[str]) -> list[Entry]:
    """Active entries whose prompt was taken back in this session and whose replacement is among ``read``, the prompts
    the caller is reading: any other run cannot know whether the replacement repeats the rule. An agent entry the user
    confirmed is not one: the confirmation was a separate act."""
    gone = _state(store, session_id)
    if not gone:
        return []

    def replaced_by(pid: str) -> str:
        for _ in range(len(gone)):   # the replacement may have been taken back too
            if pid not in gone:
                break
            pid = gone[pid]
        return pid

    return [e for e in store.active_entries()
            if e.provenance.session_id == session_id and e.provenance.prompt_id in gone
            and replaced_by(e.provenance.prompt_id) in read
            and not (e.provenance.source != "user" and e.user_authority)]


def suspend(store, session_id: str, read: set[str], texts: list[str], added: list[Entry]) -> list[str]:
    """Settle the ghosts of the prompts in ``read`` after they were read. User entries go to the review list; the
    agent's own from the abandoned branch are retired. A user rule that ``texts`` seem to repeat although the run
    recorded nothing like it (the model missed it, or it was cut off) stays, now as a rule of the new prompt."""
    done = []
    for e in ghosts(store, session_id, read):   # read again: the ledger may have changed during the model call
        if not e.user_authority:
            if store.retire(e.id, "from a branch the user took back", by="agent", session_id=session_id):
                done.append(e.id)
            continue
        said = e.evidence or e.statement
        if _repeats(said, texts) and not _repeats(said, [f"{a.statement} {a.evidence}" for a in added]):
            unstamp(store, e)
            store.log_intervention({"kind": "withdrawn_kept", "entry": e.id, "session_id": session_id,
                                    "why": "the replacement seems to repeat it"})
            continue
        store.withdraw(e.id, e.provenance.prompt_id, session_id)
        _notice(store, session_id, f"{e.id} (\"{e.statement[:160]}\") came from a message you took back, so it is "
                                   "no longer enforced. To keep it, state it again.")
        done.append(e.id)
    return done


def _repeats(said: str, texts: list[str]) -> bool:
    words = set(re.findall(r"\w+", said.casefold()))
    return bool(words) and any(has_negation(t) == has_negation(said) and
                               len(words & set(re.findall(r"\w+", t.casefold()))) / len(words) >= 0.6 for t in texts)


def unstamp(store, e: Entry) -> None:
    """The entry no longer rests on that one prompt, so taking the prompt back does not touch it."""
    if e.provenance.prompt_id:
        store.update_entry(e.id, provenance=e.provenance.__dict__ | {"prompt_id": ""})


def _notice(store, session_id: str, line: str) -> None:
    store.append_state(session_id, STATE_NOTICE, " ".join(line.split()), 20)


def pop_notice(store, session_id: str) -> str | None:
    if not store.get_state(session_id, STATE_NOTICE):
        return None
    lines = store.pop_state(session_id, STATE_NOTICE)
    return "Epistemic monitor:\n" + "\n".join(f"- {x}" for x in lines) if lines else None


# ---------------------------------------------------------------- queued prompts
def queued(text: str, prompt_id: str) -> Any:
    return {"text": text, "prompt_id": prompt_id} if prompt_id else text


def unqueue(item: Any) -> tuple[str, str]:
    """(text, prompt id) of a queue item; items written by an older version are plain strings."""
    if isinstance(item, dict):
        return str(item.get("text") or ""), str(item.get("prompt_id") or "")
    return str(item), ""


def live_items(store, session_id: str, items: list[Any]) -> list[Any]:
    gone = ids(store, session_id)
    return [x for x in items if unqueue(x)[0].strip() and unqueue(x)[1] not in gone]
