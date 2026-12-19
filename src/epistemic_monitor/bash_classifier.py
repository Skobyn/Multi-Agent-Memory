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


_OPEN_WRITE = re.compile(r"""\b(?:open\(\s*['"]([^'"]+)['"]\s*,\s*(?:mode\s*=\s*)?['"][wax]\+?b?['"]"""
                         r"""|(?:writeFileSync|writeFile|appendFileSync|appendFile)\(\s*['"]([^'"]+)['"])""")
_HEREDOC = re.compile(r"""<<-?\s*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1""")
_SEP_CHARS = set(";&|()")
_REDIRECT = re.compile(r"^\d*(?:[<>]+&?|&>>?)$")
_WRAPPERS = {"sudo": {"-u", "-g", "-C", "-h", "-p", "-U"}, "env": {"-u", "-C", "-S"}, "command": set(),
             "nice": {"-n"}, "time": set(), "nohup": set(), "exec": set()}


def _strip_heredocs(command: str) -> str:
    """Drop heredoc bodies: text written *into* a file (docs that mention `git checkout -- x`) is not a command."""
    out, lines, i = [], command.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        delims = [m.group(2) for m in _HEREDOC.finditer(line)]
        i += 1
        for d in delims:
            while i < len(lines) and lines[i].strip() != d:
                i += 1
            i += 1
    return "\n".join(out)


def _segments(command: str) -> list[list[str]]:
    segs: list[list[str]] = []
    for line in command.replace("\\\n", " ").split("\n"):
        lex = shlex.shlex(line, posix=True, punctuation_chars=";&|()<>")
        lex.whitespace_split = True
        lex.commenters = ""
        cur: list[str] = []
        skip = False
        for tok in lex:
            if skip:
                skip = False
            elif tok and set(tok) <= _SEP_CHARS:     # (an empty token is BSD `sed -i ''`, not a separator)
                segs.append(cur)
                cur = []
            elif _REDIRECT.match(tok):
                if cur and cur[-1].isdigit():
                    cur.pop()           # the `2` of `2>`
                skip = True             # `> out`, `2> err`: the next token is a redirect target, not an argument
            elif "<" in tok or ">" in tok:
                continue
            else:
                cur.append(tok)
        segs.append(cur)
    return [s for s in segs if s]


def _inplace_targets(args: list[str], script_flags: tuple[str, ...]) -> list[str] | None:
    """Files named by `sed -i` / `perl -pi`: the positional arguments after the script. None if not in-place."""
    inplace, has_script, positional, skip = False, False, [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "":
            continue                                        # BSD `sed -i ''`: an empty suffix, never a file
        if a in script_flags:
            has_script, skip = True, True
        elif a.startswith("--"):
            inplace |= a.startswith("--in-place")
            has_script |= a.startswith(("--expression=", "--file="))
        elif a.startswith("-") and len(a) > 1:
            letters = a[1:]
            inplace |= "i" in letters                       # -i, -i.bak, -pi, -ni, -ri
            if letters.endswith("e") and not letters.startswith("i"):
                has_script, skip = True, True               # perl -pe 'code', sed -ne 'x' (not sed -i.bake)
        else:
            positional.append(a)
    if not inplace:
        return None
    return positional if has_script else positional[1:]


def _unwrap(seg: list[str]) -> list[str]:
    while seg:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", seg[0]):           # FOO=1 sed ...
            seg = seg[1:]
        elif seg[0] in _WRAPPERS:
            takes, seg = _WRAPPERS[seg[0]], seg[1:]
            while seg and seg[0].startswith("-"):
                seg = seg[2:] if seg[0] in takes else seg[1:]
        else:
            return seg
    return seg


def _git_targets(rest: list[str]) -> list[str] | None:
    while rest and rest[0] in ("-C", "-c"):
        rest = rest[2:]
    if not rest:
        return None
    if rest[0] == "checkout" and "--" in rest:
        return rest[rest.index("--") + 1:]
    if rest[0] == "restore":
        flags = [a for a in rest[1:] if a.startswith("-")]
        if any(f in ("--staged", "-S") for f in flags) and not any(f in ("--worktree", "-W") for f in flags):
            return None                                     # index only, the working tree is untouched
        args, skip = [], False
        for a in rest[1:]:
            if skip:
                skip = False
            elif a in ("-s", "--source"):
                skip = True
            elif a != "--" and not a.startswith("-"):
                args.append(a)
        return args
    return None


def _detour_paths(command: str) -> tuple[list[str], list[str]]:
    """Writing rules and target paths for in-place editors, git worktree resets and script `open(p, 'w')`.
    Without paths a `path_glob_forbidden` rule or a path-scoped entry denied an Edit and then let `sed -i` /
    `git checkout --` on the same file through (2611.37500, review 2026-12-19). Returns (rules, paths)."""
    rules: list[str] = []
    out: list[str] = []
    body = _strip_heredocs(command)
    for m in _OPEN_WRITE.finditer(body):
        rules.append("py_write" if m.group(1) else "node_write")
        out.append(m.group(1) or m.group(2))
    try:
        segs = _segments(body)
    except ValueError:      # unbalanced quotes: keep what the regex found
        return rules, out
    for seg in segs:
        seg = _unwrap(seg)
        if not seg:
            continue
        prog = seg[0].rsplit("/", 1)[-1]
        found: list[str] | None = None
        if prog in ("sed", "gsed"):
            found, rule = _inplace_targets(seg[1:], ("-e", "--expression", "-f", "--file")), "sed_inplace"
        elif prog == "perl":
            found, rule = _inplace_targets(seg[1:], ("-e", "-E")), "perl_inplace"
        elif prog == "git":
            found, rule = _git_targets(seg[1:]), "git_worktree"
        if found:
            rules.append(rule)
            out += found
    return rules, out


def classify(command: str) -> Classification:
    rules, paths = _classify(command)
    if rules == ("opaque",):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(WRITES_SOURCE if rules else NO_SOURCE_WRITE, list(rules), list(paths))


@lru_cache(maxsize=128)
def _classify(command: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Cached: the gate classifies the same command once per scoped entry and falsifier."""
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
    extra_rules, extra_paths = _detour_paths(command)
    extra_paths = [p for p in extra_paths if p and not _is_non_source(p)]
    if extra_paths:
        hits += extra_rules
        paths += extra_paths
    if hits:
        return tuple(sorted(set(hits))), tuple(sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return ("opaque",), ()
    return (), ()
