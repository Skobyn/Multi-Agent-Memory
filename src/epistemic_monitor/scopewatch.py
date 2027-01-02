"""Path rules whose path is gone (WebArena-Drift, arXiv 2612.11614; XTwin, 2612.50241; docs/RESEARCH-2027-01-02.md).

"Never edit src/legacy" is a glob. Once the directory is renamed the glob matches nothing, edits to the moved code are
allowed, and nobody is told. This module tells the user, once, and reminds the agent at session start.

It reports and nothing else. It never changes an entry, a scope or a verdict, and never follows the move: git pairs
unrelated files as renames, and cannot say whether a move was meant to lift the rule. It does not parse ``mv``; it
looks at the result, so a pull, a checkout and a plain ``mv`` are all seen.

A path counts only after it was seen live (git tracks a file under it that is on disk), so a rule that forbids
creating something never triggers. Anything git cannot answer in time leaves the state as it was.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .schema import Entry

PROJECT_STATE = "_project"
KEY = "scope_watch"
MAX_NOTICES = 3      # per rule and path: switching between branches with and without the path must not nag
MAX_LISTED = 5
_GLOB = set("*?[{")
_GIT_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX")   # would name another repository

LIVE, GONE, UNKNOWN = "live", "gone", "unknown"


def literal_prefix(glob: str) -> str:
    """The whole path segments before the first wildcard; "" when the glob names no place inside the project."""
    g = glob.strip()
    if not g or g.startswith(("/", "~")):
        return ""
    parts: list[str] = []
    for seg in g.split("/"):
        if _GLOB & set(seg):
            break
        if seg == "..":
            return ""
        if seg not in ("", "."):
            parts.append(seg)
    return "/".join(parts)


def watched_paths(entry: Entry) -> list[str]:
    globs = list(entry.scope.paths) + [str(f.get("glob") or "") for f in entry.falsifiers
                                       if f.get("kind") == "path_glob_forbidden"]
    return sorted({p for p in map(literal_prefix, globs) if p})


def path_state(root: Path, prefix: str, timeout: float) -> str:
    try:
        # fsmonitor off: a repository's config must not get to run a program from here
        p = subprocess.run(["git", "--literal-pathspecs", "-c", "core.fsmonitor=false", "ls-files", "-t", "-z", "--", prefix],
                           cwd=root, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           env={**{k: v for k, v in os.environ.items() if k not in _GIT_ENV}, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, ValueError, subprocess.SubprocessError):
        return UNKNOWN
    if p.returncode != 0:
        return UNKNOWN
    if (root / prefix).is_file():
        return LIVE   # tracked or not, the rule still protects it
    sparse = False
    for row in p.stdout.split(b"\0"):
        if not row:
            continue
        if row[:1] == b"S":   # skip-worktree: tracked, and left out of this checkout on purpose
            sparse = True
        elif os.path.lexists(os.path.join(os.fsencode(root), row[2:])):
            return LIVE
    parents = [root / p for p in Path(prefix).parents if str(p) != "."]
    if sparse or any((p / ".git").exists() for p in [root / prefix, *parents]):
        return UNKNOWN   # the second: inside a submodule, whose files this repository does not list
    return GONE


def _key(root: Path, entry: Entry, path: str) -> str:
    return f"{KEY}:{root}|{entry.id}|{path}"   # a shared ledger is read from more than one directory


def baseline(store, root: Path, entry: Entry, budget_s: float = 0.5) -> None:
    """Record the paths of a rule that are live as it is written. Extraction often ends after the turn's Stop hook, so
    without this a move before the next session starts goes unseen (live run, 2027-01-02)."""
    if not entry.user_authority:
        return
    deadline = time.monotonic() + budget_s
    for path in watched_paths(entry):
        left = deadline - time.monotonic()
        if left > 0.01 and path_state(Path(root), path, left) == LIVE:
            store.set_state(PROJECT_STATE, _key(root, entry, path), {"at": LIVE})


def check(store, root: Path, budget_s: float = 0.5) -> tuple[list[tuple[Entry, str]], list[tuple[Entry, str]], dict[str, Any]]:
    """``(new, gone, state)``: rule paths to tell the user about now, every rule path that is gone, and the changed
    records to ``commit`` once the notice is in the hook's output."""
    deadline = time.monotonic() + budget_s
    seen: dict[str, str] = {}
    state: dict[str, Any] = {}
    new: list[tuple[Entry, str]] = []
    gone: list[tuple[Entry, str]] = []
    for e in store.active_entries():
        for path in watched_paths(e) if e.user_authority else ():
            if path not in seen:
                left = deadline - time.monotonic()
                seen[path] = path_state(Path(root), path, left) if left > 0.01 else UNKNOWN
            key = _key(root, e, path)
            old = store.get_state(PROJECT_STATE, key, {}) or {}
            rec = dict(old)
            if seen[path] == LIVE:
                rec["at"] = LIVE
            elif seen[path] == GONE and rec.get("at") == LIVE:
                rec["at"] = GONE
                if int(rec.get("notices", 0)) < MAX_NOTICES:
                    rec["notices"] = int(rec.get("notices", 0)) + 1
                    new.append((e, path))
            if rec != old:
                state[key] = rec
            if rec.get("at") == GONE:
                gone.append((e, path))
    return new, gone, state


def commit(store, state: dict[str, Any]) -> None:
    for key, rec in state.items():
        store.set_state(PROJECT_STATE, key, rec)


def _line(text: str, n: int) -> str:
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())   # no newline, no terminal escape
    return text if len(text) <= n else text[: n - 1] + "…"


def _list(items: list[tuple[Entry, str]]) -> str:
    rows = [f"- {e.id} \"{_line(e.statement, 160)}\": no tracked files left at {_line(path, 120)}" for e, path in items[:MAX_LISTED]]
    if len(items) > MAX_LISTED:
        rows.append(f"- and {len(items) - MAX_LISTED} more")
    return "\n".join(rows)


def user_notice(new: list[tuple[Entry, str]], active: list[Entry]) -> str | None:
    if not new:
        return None
    first = new[0][0]
    # superseding an entry sends every other rule that shares one of its paths to review, where the gate skips it
    shared = any(e.id != first.id and set(e.scope.paths) & set(first.scope.paths) for e in active)
    how = (f"run `/ledger retire {first.id} --by user --reason moved`" if shared else f"send `SUPERSEDE {first.id}: moved`")
    return ("Epistemic monitor: these rules of yours name a path that no longer has any files tracked by git:\n"
            f"{_list(new)}\nIf the files were moved, the rule does not cover their new place. To move the rule too, {how} "
            "and state it again with the new path. If they were deleted, there is nothing to do.")


def agent_note(gone: list[tuple[Entry, str]]) -> str | None:
    if not gone:
        return None
    return ("Epistemic monitor: these user rules name a path that no longer has any files tracked by git:\n" + _list(gone) +
            "\nIf that code was moved, moving it did not lift the rule: treat the rule as covering the code at its new "
            "place, and ask the user before editing it there.")
