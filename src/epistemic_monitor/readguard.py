"""Rules about reading ("never open .env", "don't look at tests/legacy") at the Read tool.

The conformance gate judges changes, so a Read never reached it. This check is separate and deterministic: it looks
only at ``read_glob_forbidden`` falsifiers of user-authority entries, calls no model, and shares no state with the
gate (a Read must not use up the deny budget or fill the tool history that process rules look back over).
Bash readers (``cat .env``) are scored by the gate like any other command. This is not secret protection: Claude
Code's own ``permissions.deny`` is.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Iterable

from .schema import Entry
from .transcript import Turn, iter_turns, own_words

KIND = "read_glob_forbidden"


def _expand(glob: str) -> list[str]:
    """``{a,b}`` alternatives, which fnmatch does not know."""
    m = re.search(r"\{([^{}]*,[^{}]*)\}", glob)
    if not m:
        return [glob]
    return [g for alt in m.group(1).split(",")[:20] for g in _expand(glob[:m.start()] + alt + glob[m.end():])][:50]


def _match(path: str, glob: str) -> str:
    """The part of ``path`` the glob names: the file, or a directory above it. "" when it names neither."""
    for tail in ("/**/*", "/**", "/*", "/"):
        if glob.endswith(tail) and len(glob) > len(tail):
            glob = glob[: -len(tail)]
            break
    if not re.search(r"[A-Za-z0-9_]", glob):   # a catch-all such as `**`
        return ""
    low = glob.lower()   # .ENV is .env on macOS and Windows
    parts = path.split("/")
    for prefix in ("/".join(parts[:n]) for n in range(len(parts), 0, -1)):
        p = prefix.lower()
        if p == low or fnmatch.fnmatchcase(p, low) or low.startswith("**/") and fnmatch.fnmatchcase(p, low[3:]) \
                or "/" not in low and fnmatch.fnmatchcase(p.rsplit("/", 1)[-1], low):
            return prefix
    return ""


def matched(path: str, glob: str, cwd: str) -> tuple[str, str]:
    """(path as the rule sees it, the part of it the glob names), or ("", ""). A glob names a file, or a directory and
    everything under it. Without a slash it matches the name at any depth (``.env``, ``*.pem``). ``docs/v1`` does not
    match ``docs/v10``. Relative globs apply inside the project only. Symlinks are followed as well."""
    full = os.path.normpath(os.path.join(cwd, os.path.expanduser(path)))
    for f, root in ((full, os.path.normpath(cwd)), (os.path.realpath(full), os.path.realpath(cwd))):
        rel = os.path.relpath(f, root)
        inside = rel != ".." and not rel.startswith("../")
        for g in _expand(os.path.expanduser(glob)):
            g = g[2:] if g.startswith("./") else g
            target = f if os.path.isabs(g) else rel if inside else ""
            part = _match(target, g) if target else ""
            if part:
                return target, part
    return "", ""


def matches(path: str, glob: str, cwd: str) -> bool:
    return bool(matched(path, glob, cwd)[1])


# ---------------------------------------------------------------- the user lifting a rule for a file
_ASKS = re.compile(r"\b(?:open|read|look|view|check|edit|update|change|fix|compare|add|set|put|see|show|review|inspect|print|"
                   r"may|can|allowed|fine|ok|okay)\b", re.I)
_FORBIDS = re.compile(r"\b(?:never|not|cannot|without|stop|avoid|keep|leave|off|closed|forbidden|prohibited|why|did|"
                      r"(?:do|does|did|must|should|ca|wo)n['\u2019 ]?t|dont)\b", re.I)


_NAME_SPAN = re.compile(r"(?<!`)`([^`\s]+)`(?!`)")   # `.env` in backticks is a name, not quoted material


def _mentions(sentence: str, target: str, part: str) -> bool:
    """Does the sentence name this file, or the directory the rule is about? A bare file name counts only for a rule
    about that file: under a directory rule, `config.py` may well be another one."""
    for tok in re.findall(r"[^\s\"'`(),;:<>]+", sentence):
        tok = tok.rstrip(".!?*").rstrip("/")
        tok = tok[2:] if tok.startswith("./") else tok
        if tok and (tok in (target, part) or "/" in tok and (target.endswith("/" + tok) or tok.endswith("/" + target))
                    or part == target and tok == os.path.basename(target)):
            return True
    return False


def lifted(entry: Entry, target: str, part: str, turns: list[Turn]) -> bool:
    """Did the user ask for this file after making the rule? The latest thing they said about it decides. The turn that
    states the rule usually names the file too, so only later turns count, and only the user's own words. A sentence
    that both asks and forbids forbids."""
    source = next((n for n, t in enumerate(turns) if t.uuid and t.uuid == entry.provenance.turn_uuid), None)
    if source is not None:
        turns = turns[source + 1:]
    else:
        turns = [t for t in turns if (t.timestamp or "")[:19] > entry.valid_from[:19]]
    name = os.path.basename(target)
    for t in reversed(turns):
        if name not in t.text and part not in t.text:   # cheap: a long transcript has to fit the 5 s hook timeout
            continue
        for sentence in reversed(re.split(r"(?<=[.!?;])\s+|\n+", own_words(_NAME_SPAN.sub(r"\1", t.text)))):
            if _mentions(sentence, target, part):
                if _FORBIDS.search(sentence):
                    return False
                if _ASKS.search(sentence):
                    return True
    return False


def forbidding(entries: Iterable[Entry], path: str, cwd: str, transcript_path: str | None = None) -> list[Entry]:
    """The active user rules that forbid reading ``path`` and that the user has not lifted for it since."""
    hits: list[tuple[Entry, str, str]] = []
    for e in entries:
        if e.status != "active" or not e.user_authority:
            continue
        found = next((m for f in e.falsifiers if f.get("kind") == KIND
                      for m in [matched(path, str(f.get("glob", "")), cwd)] if m[1]), None)
        if found:
            hits.append((e, *found))
    if not hits or not transcript_path or not Path(transcript_path).exists():
        return [e for e, _, _ in hits]
    turns = [t for t in iter_turns(transcript_path) if t.is_human and not t.is_sidechain]
    return [e for e, target, part in hits if not lifted(e, target, part, turns)]


def reason(entries: list[Entry], path: str) -> str:
    lines = [f"Epistemic monitor: a recorded rule says not to read {' '.join(path.split())}."]
    for e in entries:
        lines.append(" ".join(f"- {e.id} (user): \"{e.statement}\"".split()))
        if e.evidence:
            said = "(unverified) quoted as user" if e.evidence_unverified else "user said"
            lines.append(f"  {said}: \"{' '.join(e.evidence[:200].split())}\"")
    lines.append("Work without this file, and say so if the task needs it: only the user can lift the rule.")
    return "\n".join(lines)
