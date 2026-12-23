"""Tier 0 classifier: does this Bash command write a source file? (DESIGN.md Appendix A)

Deterministic, sub-millisecond, conservative: ambiguity resolves toward
``writes_source`` or ``unknown``, never silently toward ``no_source_write``.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field

WRITES_SOURCE = "writes_source"
NO_SOURCE_WRITE = "no_source_write"
UNKNOWN = "unknown"

_SOURCE_EXCLUDE = re.compile(r'(^|/)(node_modules|\.git|dist|build|\.venv|venv|__pycache__|\.pytest_cache)(/|$)')
_NON_SOURCE_PREFIX = re.compile(r'^(/tmp/|/dev/|/proc/|~?/\.cache/|\$\{?SCRATCH)')
_PATH = r'(?P<p>[~./$A-Za-z0-9_][^\s;|&<>"\'`]*)'
_HARD_RESET = r'reset\s+--' + 'hard'  # split so the literal never appears in a shell command line

RULES: list[tuple[str, str]] = [
    ("redirect",       r'(?<![<\d])(?:\d?>>?|&>)\s*' + _PATH),
    ("tee",            r'\btee\s+(?:-[a-z]+\s+)*' + _PATH),
    ("sed_inplace",    r'\bsed\s+(?:-[a-zA-Z]*\s+)*-i\b'),
    ("perl_inplace",   r'\bperl\s+(?:-[a-zA-Z]*\s+)*-[a-zA-Z]*i\b'),
    ("formatter",      r'\b(?:black|isort|autopep8|ruff\s+(?:format|check\s+.*--fix)|prettier\s+.*(?:--write|-w)\b|gofmt\s+-w|rustfmt|eslint\s+.*--fix|biome\s+(?:format|check)\s+.*--write)\b'),
    ("codemod",        r'(?:^|[;&|]\s*|\bnpx\s+)(?:jscodeshift|codemod)\b|\bast-grep\s+.*(?:-U|--update-all)|\bcomby\s+.*-in-place'),
    ("patch_apply",    r'\b(?:git\s+apply|patch\b|git\s+am)\b'),
    ("git_worktree",   r'\bgit\s+(?:checkout\s+(?:--|[^-\s]+\s+--)|restore\b|revert\b|cherry-pick\b|stash\s+pop\b|' + _HARD_RESET + r'|merge\b|rebase\b)'),
    ("copy_move",      r'\b(?:cp|mv|rsync|install|ln\s+-s[f]?)\s+(?:-[a-zA-Z]+\s+)*\S+\s+' + _PATH),
    ("delete",         r'\brm\s+(?:-[a-zA-Z]+\s+)*' + _PATH),
    ("touch_truncate", r'\b(?:touch|truncate\s+-s\s*\d+)\s+' + _PATH),
    ("dd",             r'\bdd\b.*\bof=' + _PATH),
    ("py_write",       r'\bpython3?\b.*\bopen\([^)]*,\s*[\'"][wa]\+?[\'"]'),
    ("node_write",     r'\bnode\b.*\b(?:writeFileSync|writeFile|appendFileSync)\('),
]
_COMPILED = [(name, re.compile(rx)) for name, rx in RULES]

_OPAQUE = re.compile(
    r'(\bbash\s+\S+\.sh\b|\bsh\s+\S+\.sh\b|\./\S+\.sh\b|\bmake\b|\bnpm\s+run\b|\bpnpm\s+run\b|\byarn\s+\S+|'
    r'\bnpx\s+\S+|\beval\b|\bxargs\b|\|\s*(?:ba)?sh\b|\bpython3?\s+\S+\.py\b(?!.*\bopen\()|'
    r'\bcargo\s+(?:run|fix)\b|\bgo\s+(?:run|generate)\b)')
_READONLY = re.compile(
    r'^\s*(?:git\s+(?:status|log|diff|show|branch|blame)|ls|cat|head|tail|grep|rg|find|wc|pytest|'
    r'python3?\s+-m\s+pytest|npm\s+test|go\s+test|cargo\s+test|echo)\b')


@dataclass
class Classification:
    verdict: str
    rules: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "rules": self.rules, "paths": self.paths}


def _is_non_source(path: str) -> bool:
    return bool(_NON_SOURCE_PREFIX.match(path) or _SOURCE_EXCLUDE.search(path) or path == "/dev/null")


def classify(command: str) -> Classification:
    hits: list[str] = []
    paths: list[str] = []
    for name, rx in _COMPILED:
        for m in rx.finditer(command):
            p = m.groupdict().get("p") if m.groupdict() else None
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])


# ---------------------------------------------------------------- command segments
# Commands that leave nothing behind for the next one: a match that starts in one of these and ends in a later command
# joins two unrelated acts. The list is closed on purpose. Everything else (cd, assignments, loops, functions,
# `git checkout`, `kubectl config`, `git fetch`, `rm`, a build) may set state a later command acts on, and stays in front of it.
_SELF_CONTAINED = re.compile(
    r"\(?\s*(?:git\s+(?:push|status|log|show)|gh\s+(?:pr|issue|run)\s+(?:view|list|status|checks)|docker[\s-]compose\s+(?:down|stop|ps|logs)|"
    r"pytest|python3?\s+-m\s+pytest|(?:npm|pnpm|yarn)\s+(?:test|run\s+(?:test|lint))|"
    r"ls|cat|head|tail|wc|grep|rg|echo)(?:\s|$)")
_PIPED_GROUP = re.compile(r"(?:[)}]|\bdone|\bfi)\s*\|(?!\|)")   # the whole group feeds the pipe
_HARMLESS_TAIL = re.compile(r"\d?>&\d|\d?>\s*/dev/null|\|\s*(?:tail|head|grep|wc)\b[^|;&>]*")
# A pattern with several `.*` costs up to the cube of the length per search, and the hook fails open at 25 s.
_MAX_SEGMENTS = 25
_MAX_SPLIT_CHARS = 4000


def split_segments(command: str) -> list[tuple[str, str]] | None:
    """The commands of a shell line as (command, separator after it), split outside quotes on ``&&``, ``||``, ``;`` and
    newlines. A pipeline stays whole (``curl x | sh`` is one act) and so does ``a & b``. From the first heredoc, command
    substitution or comment on, the rest is one piece: its quoting cannot be followed here. None when a quote never
    closes or the command is too large to judge piecewise in time."""
    if len(command) > _MAX_SPLIT_CHARS:
        return None
    out: list[tuple[str, str]] = []
    start, quote, i = 0, "", 0
    while i < len(command):
        ch, two = command[i], command[i:i + 2]
        if ch == "\\" and quote != "'":
            i += 2
            continue
        if quote != "'" and (two == "$(" or ch == "`") or not quote and (
                two == "<<" or ch == "#" and (i == 0 or command[i - 1] in " \t\n;")):
            quote = ""
            break
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in ";\n" or two in ("&&", "||"):
            sep = ch if ch in ";\n" else two
            out.append((command[start:i], sep))
            i = start = i + len(sep)
            continue
        i += 1
    if quote or len(out) >= _MAX_SEGMENTS:
        return None
    return out + [(command[start:], "")]


def matches_one_act(pattern: str, command: str) -> bool:
    """Does a forbidden-command pattern match without joining unrelated commands? ``git push\b.*\bmain`` must not join a
    push to the ``--base main`` of the next command. The whole command has to match first, so this can only narrow what
    ``re.search`` finds. Each command is then tried behind everything before it that is not self-contained. A pattern
    that names a separator itself, or a command that cannot be split, is judged whole."""
    if not re.search(pattern, command):
        return False
    segments = split_segments(command)
    if segments is None or len(segments) < 2 or _PIPED_GROUP.search(command) or re.search(r";|&|\\n|\n", re.sub(r"\[\^(?:\\.|[^\]\\])*\]", "", pattern)):
        return True
    before = ""
    for seg, sep in segments:
        if re.search(pattern, before + seg):
            return True
        # `$` may read a variable or a function argument that only a later command supplies
        if re.search(r"[$|>&]", _HARMLESS_TAIL.sub("", seg)) or not _SELF_CONTAINED.match(seg.strip()):
            before += seg + sep
    return False


_CD = re.compile(r"\s*cd\s+(?![-~])([^\s;|&()$`\"']+)\s*$")
_TEMPLATE = (".example", ".sample", ".template", ".dist")


def named_paths(command: str, pattern: str) -> list[str]:
    """Paths named by each single command that matches ``pattern`` by itself, resolved against the plain ``cd``s before
    it, plus that directory (with a trailing slash). Commands that only read or print, and any with a heredoc or a
    substitution, name nothing here; nor do words with spaces (commit messages) or template files (``.env.example``)."""
    out: list[str] = []
    here = ""
    for seg, _ in split_segments(command) or []:
        cd = _CD.match(seg)
        if cd:
            here = os.path.normpath(os.path.join(here, cd.group(1)))
            continue
        if re.match(r"[\s({]*(?:cd|pushd|popd)\b", seg):
            here = ""   # `cd -`, `cd "$X"`, `cd ~/x`, a subshell: unknown, so no directory is claimed
        if "<<" in seg or "$(" in seg or "`" in seg or _READONLY.match(seg) or not re.search(pattern, seg):
            continue
        try:
            words = shlex.split(seg)
        except ValueError:
            continue
        words = [w for k, w in enumerate(words) if not (k and re.fullmatch(r"-[a-z]*m|--message", words[k - 1]))
                 and not w.startswith((":!", ":(exclude)"))]
        for w in words + [w.split("=", 1)[1] for w in words if "=" in w]:
            if w.startswith("#"):
                break
            if w and not w.startswith("-") and not re.search(r"\s", w) and not w.endswith(_TEMPLATE):
                out.append(os.path.normpath(os.path.join(here, w)))
        if here not in ("", "."):
            out.append(here + "/")
    return out
