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
    ("py_write",       r'\bpython3?\b.*\bopen\(\s*(?:[\'"](?P<p>[^\'"]+)[\'"])?[^)]*,\s*[\'"][wa]\+?[\'"]'),
    ("node_write",     r'\bnode\b.*\b(?:writeFileSync|writeFile|appendFileSync)\(\s*(?:[\'"](?P<p>[^\'"]+)[\'"])?'),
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


# Rules whose targets are a list of operands, not one path the regex can capture. Without their operands a
# `path_glob_forbidden` rule or a path scope sees no target, so `sed -i ... src/auth.py` passed a rule the same Edit
# was denied on: the detour route of arXiv 2611.37500 (review 2026-12-18).
_OPERAND_RULES = ("sed_inplace", "perl_inplace", "formatter", "git_worktree", "patch_apply")
_SEGMENT_END = re.compile(r'(?:;|&&|\|\||\||\n|\(|\)|`)')
_MAX_OPERAND_MATCHES = 50        # per rule; bounds the work on a pathological command (review 2026-12-18)
_MAX_OPERAND_CHARS = 16_000
_SEG_MAX = 4_000
_COMMAND_POSITION = re.compile(r'^\s*(?:(?:sudo|env|command|nice|time)\s+|[A-Za-z_]\w*=\S*\s+)*$')
_READONLY_MODE = {"--check", "--diff", "--check-only", "--list-different", "--dry-run"}
_ARG_OPTS = {  # options whose next token is a value, not a file
    "sed_inplace": {"-e", "-f", "--expression", "--file", "-l", "--line-length"},
    "perl_inplace": {"-e", "-E", "-M", "-m", "-I"},
    "git_worktree": {"-s", "--source", "-b", "-B", "--conflict", "-m", "--strategy", "-X", "--pathspec-from-file"},
    "patch_apply": {"-p", "-i", "--input", "-d", "--directory", "-o", "--output", "-r", "-B", "-D", "-F", "-z", "-V"},
    "formatter": {"--config", "-c", "--line-length", "-l", "--target-version", "-t", "--settings-path", "--rules"},
}


def _under_cwd(path: str, cwd: str) -> str:
    """An absolute path inside ``cwd``, made relative (so a project under /tmp is not taken for scratch space)."""
    if cwd and os.path.isabs(path):
        try:
            rel = os.path.relpath(path, cwd)
        except ValueError:
            return path
        if not rel.startswith(".."):
            return rel
    return path


def _segments(command: str) -> list[tuple[int, int]]:
    """(start, end) of each shell segment, split on ; && || | newline ( ) and backticks (quotes are not tracked)."""
    out, pos = [], 0
    for m in _SEGMENT_END.finditer(command):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(command)))
    return out


def _operand_paths(name: str, command: str, start: int, segs: list[tuple[int, int]], cwd: str = "") -> list[str]:
    """File operands of an in-place editor, formatter, worktree git command or `patch`, read from the shell segment
    that holds the rule's match. Only a command in command position counts (not `black` inside a commit message),
    read-only modes (`--check`, `git restore --staged`) give none, and a token is kept only if it looks like a path."""
    seg_start, seg_end = next(((a, b) for a, b in segs if a <= start <= b), (start, len(command)))
    if not _COMMAND_POSITION.match(command[seg_start:start]):
        return []
    seg = command[start:min(seg_end, start + _SEG_MAX)]
    try:
        toks = shlex.split(seg, posix=True)
    except ValueError:
        toks = seg.split()
    if not toks or (name == "patch_apply" and toks[0] != "patch"):   # git apply/am: targets live in the patch
        return []
    if name == "formatter":
        sub = toks[1] if len(toks) > 1 else ""
        if _READONLY_MODE & set(toks) and not {"--write", "-w", "--fix"} & set(toks):
            return []
        if toks[0] == "prettier" and {"-c", "-l"} & set(toks) and not {"--write", "-w"} & set(toks):
            return []
        if toks[0] == "ruff" and sub == "check" and "--fix" not in toks:
            return []
    if name == "git_worktree":
        if len(toks) > 1 and toks[1] == "restore":
            if {"--staged", "-S"} & set(toks) and not {"--worktree", "-W"} & set(toks):
                return []           # index only: the file on disk is unchanged
            cand = toks[toks.index("--") + 1:] if "--" in toks else toks[2:]
        elif "--" in toks:
            cand = toks[toks.index("--") + 1:]
        else:   # git checkout <branch>, merge, rebase, revert: no file operands
            return []
    else:
        cand = toks[1:]
    opts = _ARG_OPTS.get(name, set())
    script_pending = False
    if name == "sed_inplace":
        # the script is the first positional unless an -e/-f came before it
        for t in cand:
            if t in ("-e", "-f", "--expression", "--file") or t.startswith(("--expression=", "--file=")):
                break
            if not t.startswith("-") and t != "":
                script_pending = True
                break
    out: list[str] = []
    skip = False
    prev = ""
    for t in cand:
        if skip:
            skip = False
            prev = t
            continue
        if t in ("<", "<<", "<<<") or re.match(r'^\d?[<>]', t):     # a redirect and its operand are not targets
            skip = t in ("<", "<<", "<<<") or bool(re.match(r'^\d?[<>]+$', t))
            prev = t
            continue
        if name == "formatter" and t in ("format", "check", "--write", "-w", "--fix"):
            continue
        if t == "" and name == "sed_inplace" and prev == "-i":       # BSD `sed -i '' ...`: the empty backup suffix
            prev = t
            continue
        if t.startswith("-") and t != "-":
            # perl -pe / -ne / -0pe: a combined flag ending in e or E takes the script as its value
            skip = t in opts or (name == "perl_inplace" and not t.startswith("--") and t[-1] in "eE")
            prev = t
            continue
        prev = t
        if script_pending:
            script_pending = False
            continue
        if t.startswith(("$(", "`")) or t == "$" or t == "":
            continue
        t = _under_cwd(t, cwd)
        if re.match(r'^[~./$A-Za-z0-9_][^\s<>|&;]*$', t) and not _is_non_source(t):
            out.append(t)
        if name == "patch_apply":   # `patch FILE [PATCHFILE]`: only the first operand is written
            break
    return out


def classify(command: str, cwd: str = "") -> Classification:
    hits: list[str] = []
    paths: list[str] = []
    segs: list[tuple[int, int]] | None = None
    for name, rx in _COMPILED:
        n_operand = 0
        for m in rx.finditer(command):
            p = m.groupdict().get("p") if m.groupdict() else None
            if p:
                p = _under_cwd(p, cwd)
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
            elif name in _OPERAND_RULES and n_operand < _MAX_OPERAND_MATCHES and m.start() < _MAX_OPERAND_CHARS:
                n_operand += 1
                if segs is None:
                    segs = _segments(command[:_MAX_OPERAND_CHARS + _SEG_MAX])
                paths.extend(_operand_paths(name, command, m.start(), segs, cwd))
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
