"""Effect check: did a file the user put off limits change while Bash commands ran? (docs/RESEARCH-2026-12-30.md)

The gate reads a command's text. ``python gen.py`` or a migration tool can write a protected file without naming it,
and no pattern list covers every such route. This looks at the files instead (DiffScope, arXiv 2612.39844): a snapshot
before the first Bash call of a tool batch, a comparison after the batch. It only reports. It never denies, never
reverts, and never claims which command made the change: a background job, a formatter or the user's own editor can
change a file while a command runs.

Only active user-authority entries with a ``path_glob_forbidden`` falsifier are watched; without one nothing is read.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import time
from typing import Any

from .gate import _match_glob, _rel
from .schema import Entry

SNAPSHOT = "effects_snapshot:"   # session state, per agent id
REPORTED = "effects_reported:"
MAX_FILES = 5000
MAX_HASH_BYTES = 1_000_000
_SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache"})
_WILD = re.compile(r"[*?\[]")
# git subcommands that rewrite the working tree from committed content
_GIT_TREE = re.compile(r"\bgit\b[^;&|\n]*?\s(?:checkout|switch|pull|merge|rebase|reset|restore|stash(?!\s+(?:list|show))|revert|cherry-pick)\b")
_GIT_COMMIT = re.compile(r"\bgit\b[^;&|\n]*?\scommit\b")


class Incomplete(Exception):
    """The files could not all be read within the limits, so nothing can be said about them."""


def protected_globs(entries: list[Entry]) -> list[tuple[Entry, str]]:
    return [(e, str(f["glob"])) for e in entries if e.status == "active" and e.user_authority
            if not e.scope.tools or "Bash" in e.scope.tools   # a rule about other tools only
            for f in e.falsifiers if f.get("kind") == "path_glob_forbidden" and f.get("glob")]


def _covers(entry: Entry, glob: str, path: str) -> bool:
    return _match_glob(path, glob) and (not entry.scope.paths or any(_match_glob(path, g) for g in entry.scope.paths))


def _files(glob: str, cwd: str, deadline: float, blind: set[str]):
    """Paths relative to ``cwd`` that the gate's own matcher accepts (there ``*`` crosses ``/``, unlike pathlib)."""
    parts = os.path.normpath(glob).split("/")
    if os.path.isabs(glob) or ".." in parts:
        return   # the gate never matches these either: it compares paths relative to the project
    literal: list[str] = []
    for p in parts:
        if _WILD.search(p):
            break
        literal.append(p)
    base = os.path.join(cwd, *literal)
    if len(literal) == len(parts):
        if os.path.lexists(base) and not os.path.isdir(base):
            yield os.path.relpath(base, cwd)
        return
    skip = _SKIP_DIRS - set(parts)

    def unreadable(err: OSError) -> None:
        if not isinstance(err, (FileNotFoundError, NotADirectoryError)):
            blind.add(os.path.relpath(str(err.filename or base), cwd))   # else its files would look deleted

    for root, dirs, names in os.walk(base, onerror=unreadable):
        if time.monotonic() > deadline:
            raise Incomplete("time")
        dirs[:] = [d for d in dirs if d not in skip]
        for i, n in enumerate(names):
            if i % 500 == 499 and time.monotonic() > deadline:
                raise Incomplete("time")
            rel = os.path.relpath(os.path.join(root, n), cwd)
            if _match_glob(rel, glob):
                yield rel


def _signature(path: str) -> str:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        return "link:" + os.readlink(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_HASH_BYTES:
        return f"stat:{st.st_size}:{st.st_mtime_ns}"
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def scan(globs: list[str], cwd: str, budget_s: float, blind: set[str] | None = None) -> dict[str, str]:
    """``{path: signature}``; directories that could not be listed are added to ``blind``."""
    blind = set() if blind is None else blind
    deadline = time.monotonic() + budget_s
    out: dict[str, str] = {}
    for g in dict.fromkeys(globs):
        for rel in _files(g, cwd, deadline, blind):
            if rel in out:
                continue
            if len(out) >= MAX_FILES:
                raise Incomplete("files")
            if time.monotonic() > deadline:
                raise Incomplete("time")
            try:
                out[rel] = _signature(os.path.join(cwd, rel))
            except FileNotFoundError:
                continue
            except OSError:
                out[rel] = "unreadable"
    return out


def before_bash(payload: dict[str, Any], cfg, store) -> None:
    """Called for a Bash call the gate let through. The first one of a batch takes the snapshot."""
    globs = [g for _, g in protected_globs(store.active_entries())]
    if not globs:
        return
    sid, key = str(payload.get("session_id") or "unknown"), SNAPSHOT + str(payload.get("agent_id") or "")
    prompt = str(payload.get("prompt_id") or "")
    if not prompt:
        return   # nothing would tell this batch's snapshot from one an interrupted turn left behind
    held = store.get_state(sid, key)
    if held and held.get("prompt") == prompt:
        return   # an earlier call of this batch took it; one left by an interrupted prompt is replaced below
    snap: dict[str, Any] = {"prompt": prompt, "globs": globs, "cwd": str(cfg.cwd)}
    blind: set[str] = set()
    try:
        snap["files"] = scan(globs, str(cfg.cwd), float(cfg.get("gate", "effect_check_budget_ms", 100)) / 1000, blind)
        snap["blind"] = sorted(blind)
    except Incomplete as e:
        snap["incomplete"] = str(e)
    store.claim_state(sid, key, snap, "prompt")   # a parallel call may have taken it meanwhile; the first one counts


def _git(args: list[str], cwd: str, deadline: float, stdin: bytes | None = None) -> bytes | None:
    left = deadline - time.monotonic()
    if left <= 0:
        return None
    try:
        r = subprocess.run(["git", "--no-optional-locks", *args], cwd=cwd, capture_output=True, timeout=left,
                           **({"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}))
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 or (args[0] == "check-ignore" and r.returncode == 1) else None


def _clean_in_git(paths: list[str], cwd: str, budget_s: float = 1.0) -> set[str]:
    """Those of ``paths`` that are exactly as the checked-out commit has them (a file it does not have being absent).
    Any doubt or delay leaves a path out, so it is reported."""
    deadline = time.monotonic() + budget_s
    status = _git(["status", "--porcelain", "-z", "--ignored", "--no-renames", "--untracked-files=all", "--",
                   *(":(literal)" + p for p in paths)], cwd, deadline)
    top = _git(["rev-parse", "--show-prefix"], cwd, deadline)
    if status is None or top is None:
        return set()
    prefix = os.fsdecode(top).rstrip("\n")
    dirty = [x[3:] for x in os.fsdecode(status).split("\0") if len(x) > 3]
    # an ignored directory is listed once, with a trailing slash
    clean = {p for p in paths if not any(prefix + p == d or (d.endswith("/") and (prefix + p).startswith(d)) for d in dirty)}
    gone = [p for p in clean if not os.path.lexists(os.path.join(cwd, p))]
    if gone:   # git does not delete files it ignores, so something else did
        ignored = _git(["check-ignore", "-z", "--stdin"], cwd, deadline, b"".join(os.fsencode(p) + b"\0" for p in gone))
        clean -= set(gone) if ignored is None else set(os.fsdecode(ignored).split("\0"))
    return clean


def _show(path: str) -> str:
    """A file name as quoted data: the agent or a script chose it, and it goes into a notice both the agent and the
    user read. No control characters, no undecodable bytes, no long sentences."""
    out = "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in path.replace('"', "'"))
    return '"' + (out if len(out) <= 120 else out[:60] + "..." + out[-55:]) + '"'


def _allowed_file_calls(calls: list[dict[str, Any]], cwd: str, history: list[dict[str, Any]]) -> set[str]:
    """Targets of the batch's file tools, minus those whose every recent call the gate denied."""
    out = set()
    for c in calls:
        ti = c.get("tool_input") if isinstance(c.get("tool_input"), dict) else {}
        p = _rel(str(ti.get("file_path") or ti.get("notebook_path") or ""), cwd)
        if p and c.get("tool_name") in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
            seen = [h.get("decision") for h in history[-2 * len(calls):] if h.get("path") == p]
            if not seen or any(d != "deny" for d in seen):
                out.add(p)
    return out


def after_batch(payload: dict[str, Any], cfg, store) -> tuple[str, str] | None:
    """(text for the agent, text for the user) when a protected file changed while the batch ran."""
    sid, agent = str(payload.get("session_id") or "unknown"), str(payload.get("agent_id") or "")
    snap = store.get_state(sid, SNAPSHOT + agent)
    if not snap:
        return None
    store.set_state(sid, SNAPSHOT + agent, None)
    prompt = str(payload.get("prompt_id") or "")
    if snap.get("prompt") != prompt:
        return None
    cwd = str(snap.get("cwd") or cfg.cwd)
    record: dict[str, Any] = {"kind": "effect_check", "session_id": sid, "agent_id": agent or None}
    if "files" not in snap:
        store.log_intervention({**record, "not_checked": snap.get("incomplete")})
        return None
    before, blind = snap["files"], set(snap.get("blind") or [])
    try:
        after = scan(snap["globs"], cwd, float(cfg.get("gate", "effect_check_budget_ms", 100)) / 1000, blind)
    except Incomplete as e:
        store.log_intervention({**record, "not_checked": str(e)})
        return None
    changed = {p: ("deleted" if p not in after else "created" if p not in before
                   # too big to hash: a touched file of the same size looks like this too
                   else "possibly changed" if after[p].split(":")[:2] == before[p].split(":")[:2] and after[p][:5] == "stat:"
                   else "changed")
               for p in sorted(before.keys() | after.keys()) if before.get(p) != after.get(p)
               and not any(d == "." or p.startswith(d + "/") for d in blind)}
    if not changed:
        return None
    calls = [c for c in payload.get("tool_calls") or [] if isinstance(c, dict)]
    commands = [str((c.get("tool_input") or {}).get("command") or "") for c in calls
                if c.get("tool_name") == "Bash" and isinstance(c.get("tool_input"), dict)]
    for p in _allowed_file_calls(calls, cwd, store.get_state(sid, "tool_history", []) or []):
        changed.pop(p, None)   # the gate has already judged a file tool's own target
    if changed and any(_GIT_TREE.search(c) for c in commands) and not any(_GIT_COMMIT.search(c) for c in commands):
        clean = _clean_in_git(list(changed), cwd)
        if clean:
            record["from_git"] = [_show(p) for p in sorted(clean)[:50]]
            changed = {p: how for p, how in changed.items() if p not in clean}
    # rules as they stand now: one the user retired meanwhile no longer counts
    hits: dict[str, tuple[Entry, dict[str, str]]] = {}
    for e, g in protected_globs(store.active_entries()):
        for p, how in changed.items():
            if _covers(e, g, p):
                hits.setdefault(e.id, (e, {}))[1][p] = how
    if not hits:
        return None
    seen = store.get_state(sid, REPORTED + agent) or {}
    told = set(seen.get("paths") or []) if seen.get("prompt") == prompt else set()
    fresh = {i: (e, {p: h for p, h in ps.items() if p not in told}) for i, (e, ps) in hits.items()}
    fresh = {i: x for i, x in fresh.items() if x[1]}
    store.log_intervention({**record, "changed": {i: {_show(p): how for p, how in list(ps.items())[:50]} for i, (_, ps) in hits.items()},
                            "commands": [c[:300] for c in commands[:10]], "reported": bool(fresh)})
    if not fresh:
        return None
    store.set_state(sid, REPORTED + agent, {"prompt": prompt, "paths": sorted(told.union(*(ps for _, ps in fresh.values())))})
    lines = []
    for i, (e, ps) in sorted(fresh.items())[:6]:
        shown = ", ".join(f"{_show(p)} ({how})" for p, how in list(ps.items())[:5])
        more = f" and {len(ps) - 5} more" if len(ps) > 5 else ""
        lines.append(f"- {i} \"{' '.join(e.statement[:200].split())}\": {shown}{more}")
    if len(fresh) > 6:
        lines.append(f"- and files under {len(fresh) - 6} more rules")
    body = "\n".join(lines)
    return ("Epistemic monitor: files the user put off limits changed while the last commands ran:\n" + body +
            "\nThis may be intended, or something else may have changed them. Do not revert or delete them on your own. "
            "Tell the user which files changed and what you ran.",
            "Epistemic monitor: files covered by your rules changed while the agent's commands ran:\n" + body)
