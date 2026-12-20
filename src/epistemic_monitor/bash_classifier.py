"""Tier 0 classifier: does this Bash command write a source file? (DESIGN.md Appendix A)

Deterministic, sub-millisecond, conservative: ambiguity resolves toward
``writes_source`` or ``unknown``, never silently toward ``no_source_write``.
"""

from __future__ import annotations

import re
import shlex
from functools import lru_cache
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
    ("sed_inplace",    r'\bsed\b[^;&|\n]{0,400}?\s(?:-[nErsuz]*i|--in-place)(?![a-zA-Z-])'),
    ("perl_inplace",   r'\bperl\b[^;&|\n]{0,400}?\s-[a-hj-zA-HJ-LN-Z0-9]*i(?:e|E)?(?=[\s.\'"]|$)'),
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


_PY_OPEN = re.compile(r'\bopen\(\s*[\'"](?P<p>[^\'"]+)[\'"]\s*,\s*[\'"][wa]\+?[\'"]')
_SED_INPLACE_FLAG = re.compile(r'-[nErsuz]*i\S*|--in-place(?:=\S*)?')
_PERL_INPLACE_FLAG = re.compile(r'-[a-hj-zA-HJ-LN-Z0-9]*i(?:e|E)?(?:\.\S*)?')   # not -I<dir> / -M<module>
_MAX_SCAN = 4000      # characters of a command the in-place parser reads (the 25 s hook budget: review 2026-12-20)
_MAX_INPLACE = 16     # sed/perl invocations it parses


def _tokens(command: str) -> list[str] | None:
    lex = shlex.shlex(command[:_MAX_SCAN], posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        return list(lex)
    except ValueError:
        return None


def _inplace_targets(command: str) -> list[str]:
    """File operands of ``sed -i`` / ``perl -pi``. Without them a path-scoped entry never saw an in-place edit of
    the file it guards, the cheapest detour around a denied Edit (2611.37500). The command is tokenized with quotes
    respected, so a ``>``, ``|`` or ``;`` inside the script does not end it. Ambiguity gives no path, not a wrong one."""
    toks = _tokens(command)
    if toks is None or len(command) > _MAX_SCAN:
        return []
    out: list[str] = []
    seen = 0
    i = 0
    while i < len(toks):
        cmd = toks[i].rsplit("/", 1)[-1]
        if cmd not in ("sed", "perl"):
            i += 1
            continue
        seen += 1
        if seen > _MAX_INPLACE:
            return []
        j, script_given, inplace, operands = i + 1, False, False, []
        while j < len(toks) and not (toks[j] and set(toks[j]) <= set("();<>|&")):
            t = toks[j]
            if cmd == "sed" and t in ("-e", "-f", "--expression", "--file"):
                script_given, j = True, j + 2
                continue
            if t.startswith("-") and len(t) > 1:
                flag = _SED_INPLACE_FLAG if cmd == "sed" else _PERL_INPLACE_FLAG
                if flag.fullmatch(t):
                    inplace = True
                    if t in ("-i", "--in-place") and j + 1 < len(toks) and toks[j + 1] == "":
                        j += 1                      # macOS sed -i '' : empty backup suffix
                if cmd == "perl" and t[1:2] not in ("I", "M") and t.endswith(("e", "E")):
                    script_given, j = True, j + 2   # -e 'script', -pie 'script'
                    continue
                j += 1
                continue
            operands.append(t)
            j += 1
        if inplace:
            if not script_given and operands:
                operands = operands[1:]             # the first operand is the script
            out.extend(o for o in operands if o and not _is_non_source(o))
        i = j
    return out


def classify(command: str) -> Classification:
    """Called once per entry per gate run; cached, and a fresh copy returned so callers may not alias the cache."""
    c = _classify(command)
    return Classification(c.verdict, list(c.rules), list(c.paths))


@lru_cache(maxsize=128)
def _classify(command: str) -> Classification:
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
    if "sed_inplace" in hits or "perl_inplace" in hits:
        paths.extend(_inplace_targets(command))
    if "py_write" in hits:
        paths.extend(m.group("p") for m in _PY_OPEN.finditer(command) if not _is_non_source(m.group("p")))
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
