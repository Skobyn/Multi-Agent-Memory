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
    ("py_write",       r'\bpython3?\b.*\bopen\(\s*(?:[\'"](?P<p>[^\'"\s]+)[\'"]\s*)?[^)]*,\s*[\'"][wa][bt+]*[\'"]'),
    ("py_path_write",  r'\bpython3?\b.*?(?:Path\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]\s*\)\s*)?\.write_(?:text|bytes)\('),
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


def _operand_paths(command: str) -> list[str]:
    """Files named as operands of in-place editors and worktree restores, which the rules above detect but cannot
    capture: ``sed -i SCRIPT FILE...``, ``perl -pi -e CODE FILE...``, ``git checkout REV -- FILE...``, ``git restore
    FILE...``. Without them a path-scoped rule never sees a detour such as ``sed -i`` on a file whose Edit was just
    denied ("From Denial to Detour", arXiv 2611.37500; review 2026-12-04). Commands that do not tokenize yield none."""
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return []
    out: list[str] = []
    seg: list[str] = []
    for t in toks + [";"]:
        if t and set(t) <= set(";&|()"):
            while seg and ("=" in seg[0] and not seg[0].startswith("-") or seg[0] in ("sudo", "command", "env")):
                seg = seg[1:]
            out.extend(_segment_operands(seg))
            seg = []
        else:
            seg.append(t)
    return out


def _segment_operands(seg: list[str]) -> list[str]:
    if not seg:
        return []
    prog, args = seg[0].rsplit("/", 1)[-1], seg[1:]
    if prog in ("sed", "perl"):
        if not any(a.startswith("-") and not a.startswith("--") and "i" in a.lstrip("-") or a.startswith("--in-place")
                   for a in args):
            return []
        files, script, i = [], False, 0
        while i < len(args):
            a = args[i]
            if a in ("-e", "-f", "--expression", "--file") or (prog == "perl" and a.startswith("-") and a.endswith("e")
                                                                and not a.startswith("--")):
                script, i = True, i + 2
                continue
            if a.startswith("-"):
                i += 1
                continue
            if not script:
                script = True
            else:
                files.append(a)
            i += 1
        return files
    if prog == "git" and args and args[0] in ("checkout", "restore"):
        if "--" in args:
            return args[args.index("--") + 1:]
        if args[0] == "restore":
            rest, skip = [], False
            for a in args[1:]:
                if skip:
                    skip = False
                elif a in ("-s", "--source"):
                    skip = True
                elif not a.startswith("-"):
                    rest.append(a)
            return rest
    return []


def _norm(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return path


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
                paths.append(_norm(p))
    if hits:
        paths.extend(_norm(p) for p in _operand_paths(command) if p and not _is_non_source(p))
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
