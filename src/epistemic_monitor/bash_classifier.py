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
    # `patch` as a command word, not the stem of `scripts/patch.py` (review 2026-12-15)
    ("patch_apply",    r'\bgit\s+(?:apply|am)\b|(?<![\w./=-])patch(?=\s|$)'),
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


# Rules whose regex names no target: the files they write are the path-like arguments of their own command segment.
# Without these paths a path-scoped entry is out of scope and a path_glob_forbidden falsifier cannot trip, so a denied
# Edit could be redone as `sed -i ... <file>` unchecked (arXiv 2611.37500, denial-to-detour; review 2026-12-15).
_ARG_TARGET_RULES = {"sed_inplace", "perl_inplace", "formatter", "codemod", "git_worktree"}
_EXT = re.compile(r'\.[A-Za-z0-9]{1,8}$')
_SED_EXPR = re.compile(r'^[sy]([^\w\s\\]).*\1.*\1[A-Za-z0-9]*$')
_WRITE_OPEN = re.compile(r'\b(?:open\(\s*[\'"]([^\'"]+)[\'"]\s*,\s*(?:mode\s*=\s*)?[\'"][rb]?[wax]|'
                         r'(?:writeFileSync|writeFile|appendFileSync|appendFile)\(\s*[\'"]([^\'"]+)[\'"])')
_GIT_PATHLESS = re.compile(r'\bgit\s+(?:revert|cherry-pick|stash|reset|merge|rebase)\b')
_FORMAT_READONLY = {"--check", "--diff", "--check-only", "-l", "--list-different", "--dry-run", "-c"}
# options whose value is the next token, not a file the command writes
_VALUE_OPTS = {"--config", "--exclude", "--extend-exclude", "--settings-path", "--settings-file", "--ext", "-t",
               "--transform", "--ignore-path", "--source", "-s", "--stdin-filename", "--rule", "-r", "--lang", "-f",
               "--file", "--parser", "--plugin", "--config-path", "--target-version", "--line-length", "-o", "--output"}
_SCAN_CAP = 20_000   # segment scanning is per command; past this a command is not tokenized (it still classifies)


def _segments(command: str) -> list[tuple[int, int]]:
    """Spans of the command split on ; && || | & and newlines outside quotes, so `sed 's|a|b|' f` stays whole."""
    spans, start, i, q, n = [], 0, 0, "", len(command)
    while i < n:
        c = command[i]
        if q:
            if c == "\\" and q == '"':
                i += 2
                continue
            if c == q:
                q = ""
        elif c == "\\":
            i += 2
            continue
        elif c in "'\"":
            q = c
        elif c in ";|&\n":
            spans.append((start, i))
            i += 2 if command[i:i + 2] in ("&&", "||") else 1
            start = i
            continue
        i += 1
    spans.append((start, n))
    return spans


def _segment_at(command: str, spans: list[tuple[int, int]], pos: int) -> str:
    for a, b in spans:
        if a <= pos < b or (pos == b and a == b):
            return command[a:b]
    return command[spans[-1][0]:spans[-1][1]] if spans else command


def _segment_args(seg: str, rule: str) -> list[str]:
    """Path-like arguments of one command segment: the files a target-less write rule touches."""
    try:
        tokens = shlex.split(seg, comments=False)
    except ValueError:
        tokens = seg.split()
    if not tokens or _GIT_PATHLESS.search(seg):
        return []   # a merge, revert or stash touches files the command does not name
    if rule == "formatter" and _FORMAT_READONLY & set(tokens) and not ({"-w", "--write", "--fix", "-i"} & set(tokens)):
        return []   # `black --check`, `gofmt -l`: reads only
    if rule == "git_worktree" and "--" in tokens and re.search(r'\bcheckout\b', seg):
        tokens = ["git"] + tokens[tokens.index("--") + 1:]   # `git checkout <ref> -- <paths>`: only the paths
    # sed and perl take their script as the first positional argument unless it came with -e
    editor = os.path.basename(tokens[0]) in ("sed", "perl")
    script_opts = {"-e", "--expression", "-f", "--file"}
    script_taken = not editor or any(
        t in script_opts or (tokens[0].endswith("perl") and re.match(r'-[a-zA-Z]*e$', t)) for t in tokens)
    value_opts = script_opts if editor else _VALUE_OPTS | {"-e", "--expression"}
    out: list[str] = []
    skip_next = False
    for tok in tokens[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in value_opts:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        if not script_taken:
            script_taken = True   # the script itself, whatever it contains (`s|a=1|a=2|`)
            continue
        if re.match(r'[A-Za-z_]\w*=', tok) or any(c in tok for c in "<>"):
            continue   # an env assignment or a redirection, not a file argument
        if _SED_EXPR.match(tok):
            continue
        if ("/" in tok or _EXT.search(tok)) and not tok.startswith(("http://", "https://")) and "," not in tok:
            out.append(tok)
    return out


def _is_non_source(path: str) -> bool:
    return bool(_NON_SOURCE_PREFIX.match(path) or _SOURCE_EXCLUDE.search(path) or path == "/dev/null")


def classify(command: str) -> Classification:
    hits: list[str] = []
    paths: list[str] = []
    spans: list[tuple[int, int]] | None = None
    for name, rx in _COMPILED:
        for m in rx.finditer(command):
            p = m.groupdict().get("p") if m.groupdict() else None
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
            elif (name in _ARG_TARGET_RULES or name in ("py_write", "node_write")) and len(command) <= _SCAN_CAP:
                if spans is None:
                    spans = _segments(command)
                seg = _segment_at(command, spans, m.start())
                found = ([a or b for a, b in _WRITE_OPEN.findall(seg)] if name in ("py_write", "node_write")
                         else _segment_args(seg, name))
                paths.extend(a for a in found if not _is_non_source(a))
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
