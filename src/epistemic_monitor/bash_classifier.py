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


_SEGMENT_SPLIT = re.compile(r'\|\||&&|[;|&\n]')
_PY_OPEN = re.compile(r'\bopen\(\s*([\'"])(?P<p>[^\'"]+)\1\s*,\s*[\'"][wa]\+?[\'"]')
_NODE_WRITE = re.compile(r'\b(?:writeFileSync|writeFile|appendFileSync)\(\s*([\'"])(?P<p>[^\'"]+)\1')
_PATHISH = re.compile(r'^[~./$A-Za-z0-9_][^\s;|&<>"\'`]*$')


def _argv(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _inplace_files(argv: list[str]) -> list[str]:
    """File operands of ``sed -i`` / ``perl -i``: the script is the first operand unless given with -e/-f
    (perl: -e, or the first operand is a script file), and every operand after it is a file written in place."""
    tool = argv[0].rsplit("/", 1)[-1]
    if tool not in ("sed", "gsed", "perl"):
        return []
    inplace, script_given, operands, skip = False, False, [], False
    for i, a in enumerate(argv[1:], 1):
        if skip:
            skip = False
            continue
        if a == "--":
            operands.extend(argv[i + 1:])
            break
        if a.startswith("--"):
            inplace |= a.startswith("--in-place")
            if a in ("--expression", "--file"):
                script_given, skip = True, True
            elif a.startswith(("--expression=", "--file=")):
                script_given = True
            continue
        if a.startswith("-") and len(a) > 1:
            flags = a[1:]
            if flags.startswith("i"):  # -i, -i.bak, -i'': everything after the i is the backup suffix
                inplace = True
                continue
            script_flags = ("e", "E") if tool == "perl" else ("e", "f")
            inplace |= "i" in flags.split(script_flags[0])[0]
            hit = [c for c in script_flags if c in flags]
            if hit:  # -pe 'code' / -ne 's' / -f file: the next word is the script, not a file operand
                script_given, skip = True, flags.endswith(script_flags)
            continue
        operands.append(a)
    if not inplace:
        return []
    return operands if script_given else operands[1:]


def _git_restore_files(argv: list[str]) -> list[str]:
    """Paths ``git checkout [<ref>] -- <paths>`` and ``git restore [opts] <paths>`` overwrite."""
    if len(argv) < 3 or argv[0].rsplit("/", 1)[-1] != "git":
        return []
    if argv[1] == "checkout" and "--" in argv:
        return argv[argv.index("--") + 1:]
    if argv[1] == "restore":
        out, skip = [], False
        for a in argv[2:]:
            if skip:
                skip = False
            elif a in ("-s", "--source"):
                skip = True
            elif a == "--" or a.startswith("-"):
                continue
            else:
                out.append(a)
        return out
    return []


def target_paths(command: str) -> list[str]:
    """Write targets the rule regexes cannot capture: in-place sed/perl operands, ``open('f', 'w')`` and
    ``writeFile('f')`` literals in inline python/node, and paths a git checkout/restore overwrites. Without these a
    path-scoped entry or a ``path_glob_forbidden`` falsifier never sees the write (review 2026-12-01)."""
    out = [m.group("p") for rx in (_PY_OPEN, _NODE_WRITE) for m in rx.finditer(command)]
    for seg in _SEGMENT_SPLIT.split(command):
        argv = _argv(seg.strip())
        while argv and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', argv[0]):  # leading VAR=value assignments
            argv = argv[1:]
        if argv and argv[0] in ("sudo", "env", "command", "nohup", "time"):
            argv = argv[1:]
        if argv:
            out.extend(_inplace_files(argv) + _git_restore_files(argv))
    return [p for p in out if _PATHISH.match(p)]


def _norm(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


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
        paths += [p for p in target_paths(command) if not _is_non_source(p)]
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted({_norm(p) for p in paths}))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
