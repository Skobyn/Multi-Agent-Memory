"""Tier 0 classifier: does this Bash command write a source file? (DESIGN.md Appendix A)

Deterministic, sub-millisecond, conservative: ambiguity resolves toward
``writes_source`` or ``unknown``, never silently toward ``no_source_write``.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from functools import lru_cache

WRITES_SOURCE = "writes_source"
NO_SOURCE_WRITE = "no_source_write"
UNKNOWN = "unknown"

_SOURCE_EXCLUDE = re.compile(r'(^|/)(node_modules|\.git|dist|build|\.venv|venv|__pycache__|\.pytest_cache)(/|$)')
_NON_SOURCE_PREFIX = re.compile(r'^(/tmp/|/dev/|/proc/|~?/\.cache/|\$\{?SCRATCH)')
_PATH = r'(?P<p>[~./$A-Za-z0-9_][^\s;|&<>"\'`]*)'
_HARD_RESET = r'reset\s+--' + 'hard'  # split so the literal never appears in a shell command line

# perl switches that take no argument and so may precede -i in one cluster (-Ilib, -Mstrict are not in-place)
_PERL_NOARG = r'[0-9aclnpsStTuUwWX]'

RULES: list[tuple[str, str]] = [
    ("redirect",       r'(?<![<\d])(?:\d?>>?|&>)\s*' + _PATH),
    ("tee",            r'\btee\s+(?:-[a-z]+\s+)*' + _PATH),
    ("sed_inplace",    r'\bsed\b[^;&|\n]{0,256}?\s(?:-[a-zA-Z]*i|--in-place)'),   # -i, -ni, -i.bak, --in-place
    ("perl_inplace",   r'\bperl\b[^;&|\n]{0,256}?\s-' + _PERL_NOARG + r'*i'),  # -pi, -i, -pie (suffix "e")
    ("formatter",      r'\b(?:black|isort|autopep8|ruff\s+(?:format|check\s+.*--fix)|prettier\s+.*(?:--write|-w)\b|gofmt\s+-w|rustfmt|eslint\s+.*--fix|biome\s+(?:format|check)\s+.*--write)\b'),
    ("codemod",        r'(?:^|[;&|]\s*|\bnpx\s+)(?:jscodeshift|codemod)\b|\bast-grep\s+.*(?:-U|--update-all)|\bcomby\s+.*-in-place'),
    ("patch_apply",    r'\b(?:git\s+apply|patch\b|git\s+am)\b'),
    ("git_worktree",   r'\bgit\s+(?:-C\s+\S+\s+)?(?:checkout\s+(?:--|[^-\s]+\s+--)|restore\b|revert\b|cherry-pick\b|stash\s+pop\b|' + _HARD_RESET + r'|merge\b|rebase\b)'),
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


_SEGMENT_END = re.compile(r'^[;&|<>()]+$')


def _segments(command: str) -> list[list[str]]:
    """Simple commands as shell words, split at ; && || | & and redirections (quote-aware)."""
    try:
        # a newline ends a command; inside a quoted argument the inserted ";" stays part of that word
        lex = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:   # unbalanced quotes: no operands rather than wrong ones
        return []
    out: list[list[str]] = [[]]
    for t in tokens:
        if _SEGMENT_END.match(t):
            out.append([])
        else:
            out[-1].append(t)
    return [seg for seg in out if seg]


def _script_then_files(args: list[str], script_flags: str, suffix_flag: str, long_script: tuple[str, ...],
                       value_flags: str = "") -> list[str]:
    """Operands of sed/perl: the first non-option is the script unless -e/-f (perl -e/-E) supplied one; the rest are
    the files edited in place. In a short-option cluster the in-place flag takes the rest as its backup suffix
    (``perl -pie`` is -p -i with suffix "e")."""
    files: list[str] = []
    has_script, i, operands_only = False, 0, False
    while i < len(args):
        t = args[i]
        i += 1
        if not t:                      # BSD `sed -i '' ...`: the empty suffix argument
            continue
        if not operands_only and t == "--":
            operands_only = True
            continue
        if not operands_only and t.startswith("--"):
            name = t.split("=", 1)[0]
            if name in long_script:
                has_script = True
                i += 0 if "=" in t else 1
            continue
        if not operands_only and t.startswith("-") and len(t) > 1:
            for j, ch in enumerate(t[1:]):
                if ch == suffix_flag:
                    break
                if ch in script_flags or ch in value_flags:
                    has_script = has_script or ch in script_flags
                    if j == len(t) - 2:   # the script (or the option's value) is the next word
                        i += 1
                    break
            continue
        if not has_script:
            has_script = True
            continue
        files.append(t)
    return files


def _git_worktree_files(args: list[str]) -> list[str]:
    """Paths a `git checkout ... -- <paths>` or `git restore <paths>` overwrites."""
    base = ""
    while args and args[0] in ("-C", "-c"):     # git -C dir checkout ...: paths are relative to dir
        if args[0] == "-C" and len(args) > 1:
            base = args[1].rstrip("/") + "/"
        args = args[2:]
    return [base + p if base and not p.startswith("/") else p for p in _git_operands(args)]


def _git_operands(args: list[str]) -> list[str]:
    if not args:
        return []
    sub, rest = args[0], args[1:]
    if "--" in rest and sub in ("checkout", "restore"):
        return rest[rest.index("--") + 1:]
    if sub == "restore":
        out, skip = [], False
        for t in rest:
            if skip:
                skip = False
            elif t in ("-s", "--source", "--pathspec-from-file"):
                skip = True
            elif not t.startswith("-"):
                out.append(t)
        return out
    return []


def _plausible_path(p: str) -> bool:
    """Drop words that are not file names: fd numbers (2>/dev/null), substitutions ($(...), backticks)."""
    return (bool(p) and not p.isdigit() and "$" not in p and "`" not in p and not p.startswith("-")
            and p not in ("{}", "+", ";") and not _is_non_source(p))


def _inplace_paths(command: str) -> tuple[set[str] | None, list[str]]:
    """File operands of in-place editors. The write rules above match these commands but capture no path, so a rule
    scoped to src/payments/* never saw `sed -i ... src/payments/charge.py` (adversarial probe, 2026-12-11).
    Also returns which in-place rules the parsed commands confirm (None when the command does not parse)."""
    paths: list[str] = []
    segments = _segments(command)
    if not segments:
        return None, []
    confirmed: set[str] = set()
    for seg in segments:
        while seg and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', seg[0]):
            seg = seg[1:]
        # the editor may sit behind a wrapper (sudo -u bob, env -i, time, xargs, `do` in a loop): look at every word
        names = [t.rsplit("/", 1)[-1] for t in seg]
        for k, name in enumerate(names):
            rest = seg[k + 1:]
            if name in ("sed", "gsed") and any(t.startswith("-i") or t.startswith("--in-place") or
                                               (re.match(r'^-[a-zA-Z]+$', t) and "i" in t) for t in rest):
                confirmed.add("sed_inplace")
                paths += _script_then_files(rest, "ef", "i", ("--expression", "--file"), value_flags="l")
                break
            if name == "perl" and any(re.match(r'^-' + _PERL_NOARG + r'*i', t) for t in rest):
                confirmed.add("perl_inplace")
                paths += _script_then_files(rest, "eE", "i", (), value_flags="IM")
                break
        if names and names[0] == "git":
            paths += _git_worktree_files(seg[1:])
    return confirmed, [p for p in paths if _plausible_path(p)]


def classify(command: str) -> Classification:
    """Cached: one gate evaluation classifies the same command many times (scope, falsifiers, is_mutating)."""
    verdict, rules, paths = _classify(command)
    return Classification(verdict, list(rules), list(paths))


@lru_cache(maxsize=64)
def _classify(command: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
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
    if {"sed_inplace", "perl_inplace", "git_worktree"} & set(hits):
        # The verdict stays with the regex even when the parse finds no editor: `bash -c 'sed -i ...'` and
        # `ssh host 'sed -i ...'` hide a real one in a quoted word, and ambiguity resolves toward writes_source.
        _confirmed, extra = _inplace_paths(command)
        paths += extra
    if hits:
        return WRITES_SOURCE, tuple(sorted(set(hits))), tuple(sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return UNKNOWN, ("opaque",), ()
    return NO_SOURCE_WRITE, (), ()
