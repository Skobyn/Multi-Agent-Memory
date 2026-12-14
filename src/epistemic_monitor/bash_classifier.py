"""Tier 0 classifier: does this Bash command write a source file? (DESIGN.md Appendix A)

Deterministic, sub-millisecond, conservative: ambiguity resolves toward
``writes_source`` or ``unknown``, never silently toward ``no_source_write``.
"""

from __future__ import annotations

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
    ("sed_inplace",    r'\bsed\s+(?:-[a-zA-Z]*\s+)*(?:-[a-zA-Z]*i|--in-place)'),
    ("perl_inplace",   r'\bperl\s+(?:-[a-zA-Z0-9]*\s+)*-[a-zA-Z0-9]*i'),
    ("formatter",      r'\b(?:black|isort|autopep8|ruff\s+(?:format|check\s+.*--fix)|prettier\s+.*(?:--write|-w)\b|gofmt\s+-w|rustfmt|eslint\s+.*--fix|biome\s+(?:format|check)\s+.*--write)\b'),
    ("codemod",        r'(?:^|[;&|]\s*|\bnpx\s+)(?:jscodeshift|codemod)\b|\bast-grep\s+.*(?:-U|--update-all)|\bcomby\s+.*-in-place'),
    ("patch_apply",    r'\b(?:git\s+apply|patch\b|git\s+am)\b'),
    ("git_worktree",   r'\bgit\s+(?:checkout\s+(?:--|[^-\s]+\s+--)|restore\b|revert\b|cherry-pick\b|stash\s+pop\b|' + _HARD_RESET + r'|merge\b|rebase\b)'),
    ("copy_move",      r'\b(?:cp|mv|rsync|install|ln\s+-s[f]?)\s+(?:-[a-zA-Z]+\s+)*\S+\s+' + _PATH),
    ("delete",         r'\brm\s+(?:-[a-zA-Z]+\s+)*' + _PATH),
    ("touch_truncate", r'\b(?:touch|truncate\s+-s\s*\d+)\s+' + _PATH),
    ("dd",             r'\bdd\b.*\bof=' + _PATH),
    # detour targets (2026-12-14, arXiv 2611.37500): the same write as a denied Edit, through another command. These
    # capture the path so a path-scoped user rule trips at Tier 0 instead of falling to a p >= 0.9 model score.
    # (Python writes are matched in classify(), after the first `python`, so the scan stays linear.)
    ("git_worktree",   r'\bgit\s+(?:checkout|restore)\b(?![^;&|\n]{0,400}?--staged\b(?![^;&|\n]{0,400}?--worktree))'
                       r'[^;&|\n]{0,400}?\s--\s+' + _PATH),
    ("yq_inplace",     r'\byq\s+(?:(?:e|eval|eval-all|ea)\s+)?(?:-[a-zA-Z]+\s+)*(?:-i|--inplace)\b'),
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


_PYTHON = re.compile(r'\bpython3?\b')
_PY_WRITES = [
    re.compile(r'\bopen\(\s*(?:file\s*=\s*)?[rbfu]?[\'"](?P<p>[^\'"\n]+)[\'"]\s*,[^)\n]{0,200}?'
               r'(?:mode\s*=\s*)?[rbfu]?[\'"][wax]\+?b?[\'"]'),
    re.compile(r'\bPath\(\s*[rbfu]?[\'"](?P<p>[^\'"\n]+)[\'"]\s*\)\s*\.\s*write_(?:text|bytes)\('),
    re.compile(r'\bopen\([^)\n]{0,300},\s*(?:mode\s*=\s*)?[\'"][wax]\+?b?[\'"]'),   # a write whose path is not a literal
]
_INPLACE = {"sed_inplace": "sed", "perl_inplace": "perl", "yq_inplace": "yq"}
_SCRIPT_OPTS = {"sed": ("-e", "--expression", "-f", "--file"), "perl": ("-e", "-E"), "yq": ()}
_SEGMENT_SPLIT = re.compile(r'\|\||&&|[;|&\n]')


def _inplace_targets(command: str, start: int, prog: str) -> list[str]:
    """The file operands of an in-place editor (``sed -i``, ``perl -pi``, ``yq -i``) starting at ``start``: the
    tokens after the program that are not options and not the script. Best effort: unparseable quoting gives []."""
    seg = _SEGMENT_SPLIT.split(command[start:start + 2000], maxsplit=1)[0]   # bounded: one shlex pass per match
    try:
        toks = shlex.split(seg)
    except ValueError:
        return []
    if not toks:
        return []
    script_given, skip, out = False, False, []
    rest = toks[1:]
    if prog == "yq" and rest and rest[0] in ("e", "eval", "eval-all", "ea"):
        rest = rest[1:]
    for i, tok in enumerate(rest):
        if skip:
            skip = False
            continue
        if tok.startswith("-"):
            if tok in _SCRIPT_OPTS[prog] or (prog == "perl" and tok.endswith("e")) or (prog == "sed" and tok == "-ie"):
                script_given, skip = True, True   # -ie is GNU sed's -i with suffix "e"; its script follows as usual
                if prog == "sed" and tok == "-ie":
                    script_given, skip = False, False
            elif prog == "sed" and tok == "-i" and i + 1 < len(rest) and rest[i + 1] == "":
                skip = True   # BSD sed: -i '' (empty backup suffix)
            continue
        if not script_given:
            script_given = True   # the first operand is the script (sed 's/a/b/', yq '.x = 1')
            continue
        out.append(tok)
    return out


def classify(command: str) -> Classification:
    hits: list[str] = []
    paths: list[str] = []
    parsed = 0   # in-place editor operand parses, capped
    for name, rx in _COMPILED:
        for m in rx.finditer(command):
            p = m.groupdict().get("p") if m.groupdict() else None
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
            elif name in _INPLACE and parsed < 20:
                parsed += 1
                paths.extend(t for t in _inplace_targets(command, m.start(), _INPLACE[name]) if not _is_non_source(t))
    py = _PYTHON.search(command)
    if py:
        for rx in _PY_WRITES:
            for m in rx.finditer(command, py.end()):
                p = m.groupdict().get("p")
                if p and _is_non_source(p):
                    continue
                hits.append("py_write")
                if p:
                    paths.append(p)
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
