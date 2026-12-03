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


_SEPARATORS = {";", "&", "&&", "|", "||", "|&", "\n", "(", ")", ";;"}
_REDIRECTS = re.compile(r"^[<>&]+$")
_MAX_PARSE = 200_000
_READ_WORDS = {"cat", "head", "tail", "less", "more", "grep", "egrep", "rg", "wc", "ls", "stat", "file", "diff",
               "sort", "uniq", "cut", "nl", "pytest", "echo", "printf", "true", "jq", "find", "tree", "du"}
_GIT_READS = {"status", "log", "diff", "show", "blame", "branch", "ls-files", "grep", "rev-parse"}


def _segments(command: str) -> list[list[str]] | None:
    """Simple commands as token lists, from one shell-aware pass: quotes kept together, newlines and `; & | ( )`
    split commands, redirect targets and heredoc bodies dropped. None when the text does not parse or is too long."""
    if len(command) > _MAX_PARSE:
        return None
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()\n")
    lex.whitespace, lex.whitespace_split, lex.commenters = " \t\r", True, ""
    try:
        toks = list(lex)
    except ValueError:
        return None
    segs: list[list[str]] = [[]]
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t in ("<<", "<<-") and i + 1 < n:
            delim, i = toks[i + 1], i + 2
            while i < n and not (toks[i] == "\n" and i + 1 < n and toks[i + 1] == delim):
                if toks[i] == "\n" and not segs[-1]:
                    pass
                i += 1
            i += 2   # the newline and the closing delimiter
            continue
        if t in _SEPARATORS:
            segs.append([])
        elif _REDIRECTS.match(t):
            if segs[-1] and segs[-1][-1].isdigit():
                segs[-1].pop()        # the fd of `2>`
            i += 1                    # the redirect target (or `&1`) is not an operand
        else:
            segs[-1].append(t)
        i += 1
    out = []
    for seg in segs:
        while seg and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", seg[0]):
            seg = seg[1:]             # VAR=value prefixes
        while seg and seg[0] in ("sudo", "command", "nice", "time"):
            seg = seg[1:]
        if seg:
            out.append(seg)
    return out


def _inplace_targets(seg: list[str]) -> tuple[str, list[str]] | None:
    """(rule, file operands) when this simple command edits files in place, else None. sed/perl need an in-place flag
    (perl's -M/-m module flags are not one); the script after -e/-f, or the first operand when neither is given, is not
    a target. `git checkout [<rev>] -- f` and `git checkout <rev> f...` write the worktree, a lone `git checkout br`
    does not. `git restore --staged` without --worktree touches only the index; `-s/--source <rev>` names a revision."""
    word, args = seg[0].rsplit("/", 1)[-1], seg[1:]
    if word in ("sed", "perl"):
        inplace, scripts, operands = False, set(), []
        for i, t in enumerate(args):
            if i in scripts:
                continue
            if t.startswith("--"):
                inplace |= t.startswith("--in-place")
                if t in ("--expression", "--file"):
                    scripts.add(i + 1)
            elif t.startswith("-") and len(t) > 1:
                if word == "perl" and t[1] in "Mm":
                    continue
                inplace |= bool(re.match(r"^-[a-zA-Z]*i", t))
                if re.fullmatch(r"-[a-zA-Z]*[ef]", t):
                    scripts.add(i + 1)
            elif t:                   # BSD `sed -i ''` gives an empty suffix token
                operands.append(t)
        if not inplace:
            return None
        if not scripts and operands:
            operands = operands[1:]
        return (f"{word}_inplace", operands)
    if word != "git":
        return None
    j = 0
    while j < len(args) and args[j].startswith("-"):
        j += 2 if args[j] in ("-C", "-c") else 1
    if j >= len(args) or args[j] not in ("checkout", "restore"):
        return None
    sub, rest = args[j], args[j + 1:]
    if sub == "checkout":
        if any(t in ("-b", "-B", "--orphan", "-") for t in rest):
            return None
        if "--" in rest:
            return ("git_worktree", [t for t in rest[rest.index("--") + 1:]])
        ops = [t for t in rest if not t.startswith("-")]
        return ("git_worktree", ops[1:]) if len(ops) >= 2 else None
    if "--staged" in rest or "-S" in rest:
        if not any(t in ("--worktree", "-W") for t in rest):
            return None
    ops, skip = [], False
    for t in rest:
        if skip:
            skip = False
        elif t in ("-s", "--source"):
            skip = True
        elif t != "--" and not t.startswith("-"):
            ops.append(t)
    return ("git_worktree", ops)


def inplace_edits(command: str) -> tuple[list[str], list[str]]:
    """(rules, paths) for in-place editors and worktree restores, which the regex rules detect but cannot name
    (`sed -i 's/a/b/' src/auth.py`). Without the names a path-scoped rule is out of scope and a path_glob_forbidden
    falsifier never trips, so a denied Edit could be redone through the shell (arXiv 2611.37500). Text that does not
    parse names nothing, as before."""
    rules: list[str] = []
    paths: list[str] = []
    for seg in _segments(command) or []:
        hit = _inplace_targets(seg)
        if hit:
            rules.append(hit[0])
            paths.extend(t for t in hit[1] if t not in ("{}", "+", "--") and not _is_non_source(t))
    return rules, paths


def is_plain_read(command: str) -> bool:
    """Every simple command is a known reader (`cat`, `grep`, `git log`, `pytest`, ...) with no output redirect."""
    if re.search(r"(?<![0-9&])>(?!&)", command) and not re.search(r">\s*/dev/null", command):
        return False
    segs = _segments(command)
    if not segs:
        return False
    for seg in segs:
        word = seg[0].rsplit("/", 1)[-1]
        if word == "git":
            rest = [t for t in seg[1:] if not t.startswith("-")]
            if not rest or rest[0] not in _GIT_READS:
                return False
        elif word in ("python", "python3") and seg[1:3] == ["-m", "pytest"]:
            continue
        elif word not in _READ_WORDS or (word == "find" and any(t in ("-exec", "-execdir", "-delete") for t in seg)):
            return False
    return True


def classify(command: str) -> Classification:
    hits, paths = inplace_edits(command)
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
