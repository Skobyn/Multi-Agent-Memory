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


_PY_OPEN = re.compile(r'\bopen\(\s*([\'"])(?P<p>[^\'"]+)\1\s*,\s*[\'"][wa]\+?[\'"]')
_NODE_WRITE = re.compile(r'\b(?:writeFileSync|writeFile|appendFileSync)\(\s*([\'"])(?P<p>[^\'"]+)\1')
_PATHISH = re.compile(r'^[~./A-Za-z0-9_][^\s;|&<>"\'`$()]*$')
_HEREDOC = re.compile(r'<<-?\s*([\'"]?)([A-Za-z_][A-Za-z0-9_]*)\1')
_OPERATOR = re.compile(r'^[;&|()<>]+$')
_PREFIX = {"sudo": {"-u", "-g", "-C", "-h", "-p"}, "env": {"-u", "-C", "-S"}, "command": set(), "nohup": set(),
           "time": {"-f", "-o"}, "exec": set(), "nice": {"-n"}}
_SED_ARG = {"l"}  # sed options that take the next word (-l N); -e/-f handled as script options


def _strip_heredocs(command: str) -> str:
    """Drop heredoc bodies: their text is data fed to a command, not commands (a body that mentions `sed -i f` is not
    a write of f). The inline python/node regexes still read the raw command, where a heredoc script is a real write."""
    out, pending = [], []
    for line in command.split("\n"):
        if pending:
            if line.strip() == pending[0]:
                pending.pop(0)
            continue
        out.append(line)
        pending.extend(m.group(2) for m in _HEREDOC.finditer(line))
    return "\n".join(out)


def _segments(command: str) -> list[list[str]]:
    """Simple commands as argv lists, split on shell operators only outside quotes (one shlex pass over the whole
    command, so a `;`, `|` or `&` inside a quoted sed script or commit message is not a command boundary)."""
    text = _strip_heredocs(command)
    try:
        lx = shlex.shlex(text, posix=True, punctuation_chars=True)
        lx.whitespace_split = True
        lx.commenters = ""
        tokens = list(lx)
    except ValueError:  # unbalanced quotes: fall back to whitespace words, split on bare operators
        tokens = re.findall(r"[;&|()<>]+|[^\s;&|()<>]+", text)
    segs, cur = [], []
    for t in tokens:
        if _OPERATOR.match(t):
            if cur:
                segs.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        segs.append(cur)
    return segs


def _drop_prefixes(argv: list[str]) -> list[str]:
    """Strip `VAR=x`, and `sudo -u me` / `env -i` / `time -p` / `nohup` style wrappers with their options."""
    changed = True
    while argv and changed:
        changed = False
        while argv and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', argv[0]):
            argv, changed = argv[1:], True
        if argv and argv[0] in _PREFIX:
            takes = _PREFIX[argv[0]]
            argv, changed = argv[1:], True
            while argv and argv[0].startswith("-") and argv[0] != "-":
                argv = argv[2:] if argv[0] in takes else argv[1:]
    return argv


def _inplace_files(argv: list[str]) -> list[str]:
    """File operands of ``sed -i`` / ``perl -i``. In a flag cluster everything after the ``i`` is the backup suffix
    (``-pi.save``, ``-i.bak``), as both tools parse it. The script is the first operand unless given with -e/-f
    (perl: -e/-E). BSD ``sed -i ''`` takes the empty word as the suffix."""
    tool = argv[0].rsplit("/", 1)[-1]
    if tool not in ("sed", "gsed", "perl"):
        return []
    script_opts = ("e", "E") if tool == "perl" else ("e", "f")
    arg_opts = script_opts + (tuple(_SED_ARG) if tool != "perl" else ())
    inplace, script_given, operands, skip = False, False, [], False
    args = argv[1:]
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a == "--":
            operands.extend(args[i + 1:])
            break
        if a.startswith("--"):
            inplace |= a.startswith("--in-place")
            if a in ("--expression", "--file", "--line-length"):
                script_given |= a != "--line-length"
                skip = True
            elif a.startswith(("--expression=", "--file=")):
                script_given = True
            continue
        if a.startswith("-") and len(a) > 1:
            flags = a[1:]
            for j, c in enumerate(flags):
                if c == "i":  # the rest of the cluster is the backup suffix
                    inplace = True
                    if j == len(flags) - 1 and tool != "perl" and i + 1 < len(args) and args[i + 1] == "":
                        skip = True  # BSD: sed -i '' ...
                    break
                if c in arg_opts:  # -e/-f/-l: the argument is the rest of the cluster, or the next word
                    script_given |= c in script_opts
                    skip = j == len(flags) - 1
                    break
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
    path-scoped entry or a ``path_glob_forbidden`` falsifier never sees the write (review 2026-12-01). Operands that
    are shell expansions (`$(...)`, `$VAR`) are dropped: the gate cannot know what they name."""
    out = [m.group("p") for rx in (_PY_OPEN, _NODE_WRITE) for m in rx.finditer(command)]
    for argv in _segments(command):
        argv = _drop_prefixes(argv)
        if argv:
            out.extend(_inplace_files(argv) + _git_restore_files(argv))
    return [p for p in out if _PATHISH.match(p) and p not in (".", "./")]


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
