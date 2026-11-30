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


_SEGMENT_SPLIT = re.compile(r'\s*(?:&&|\|\||;|\||\n)\s*')
_OPS = {";", "&&", "||", "|", "&", "|&", ";;", ";&", "(", ")", "((", "))"}
_REDIR = re.compile(r'^[<>&]*[<>][<>&|]*$')
MAX_PARSE_CHARS = 20_000
_PY_NODE = re.compile(r'python3?(?:\.\d+)?|node')
# a write, not a read: open(p, 'w'|'a'|'x'|'+'), Path(p).write_*, fs.writeFile*/appendFile* (review 2026-11-30)
_WRITE_CALL = re.compile(
    r'\bopen\(\s*([\'"])(?P<a>[^\'"]+)\1\s*,\s*(?:mode\s*=\s*)?[\'"][^\'"]*[wax+]'
    r'|\bPath\(\s*([\'"])(?P<b>[^\'"]+)\3\s*\)\s*\.\s*(?:write_text|write_bytes|touch|unlink|open\(\s*[\'"][^\'"]*[wax+])'
    r'|\b(?:writeFileSync|writeFile|appendFileSync|appendFile)\(\s*([\'"])(?P<c>[^\'"]+)\5')


@dataclass
class Segment:
    argv: list[str]
    stdin: str = ""


def segments(command: str) -> list[Segment]:
    """Simple commands of a shell line, quote-aware (a `;` inside `sed 's/a/b/;s/c/d/'` is not a separator).
    Redirections are taken out of argv; `< file` is kept as the segment's stdin."""
    text = command[:MAX_PARSE_CHARS]
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        toks = list(lex)
    except ValueError:
        return [Segment(seg.split()) for seg in _SEGMENT_SPLIT.split(text) if seg.strip()]
    out: list[Segment] = [Segment([])]
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _OPS:
            out.append(Segment([]))
        elif _REDIR.match(t):
            if out[-1].argv and out[-1].argv[-1].isdigit():
                out[-1].argv.pop()
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if t == "<" and nxt:
                out[-1].stdin = nxt
            i += 1  # skip the redirection's operand
        else:
            out[-1].argv.append(t)
        i += 1
    return [s for s in out if s.argv or s.stdin]


def _strip_prefix(argv: list[str]) -> list[str]:
    while argv and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*|sudo|env|command|nice|time|exec', argv[0]):
        argv = argv[1:]
    return argv


def _target_args(command: str) -> list[str]:
    """Write targets of rules whose regex has no path group (review 2026-11-30, 2611.37500): `sed -i`,
    `perl -i`, `git checkout -- p` / `git restore p`, and the path of an inline `python -c` / `node -e` write.
    Without them a path-scoped entry never saw these commands at all. A preceding `cd dir` is followed."""
    out: list[str] = []
    cwd = ""
    for seg in segments(command):
        argv = _strip_prefix(seg.argv)
        if not argv:
            continue
        prog = os.path.basename(argv[0])
        rest = argv[1:]
        found: list[str] = []
        if prog == "cd":
            d = rest[0] if rest else ""
            cwd = "" if not d or d.startswith(("~", "$")) else (d if os.path.isabs(d) else os.path.normpath(os.path.join(cwd, d)))
            continue
        if prog in ("sed", "perl") and any(a.startswith("-") and not a.startswith("--") and "i" in a[1:] for a in rest):
            script_given = False
            skip = False
            positional: list[str] = []
            for a in rest:
                if skip:
                    skip = False
                    continue
                if a in ("-e", "-f", "--expression", "--file"):
                    script_given, skip = True, True
                    continue
                if a.startswith("-"):
                    if prog == "perl" and "e" in a[1:]:
                        script_given, skip = True, True
                    continue
                positional.append(a)
            found = positional if script_given else positional[1:]
        elif prog == "git" and rest and rest[0] in ("checkout", "restore"):
            if "--" in rest:
                found = rest[rest.index("--") + 1:]
            elif rest[0] == "restore":
                skip = False
                for a in rest[1:]:
                    if skip:
                        skip = False
                    elif a in ("-s", "--source"):
                        skip = True
                    elif not a.startswith("-"):
                        found.append(a)
        elif _PY_NODE.fullmatch(prog):
            for flag in ("-c", "-e"):
                if flag in rest and rest.index(flag) + 1 < len(rest):
                    for m in _WRITE_CALL.finditer(rest[rest.index(flag) + 1]):
                        found.append(m.group("a") or m.group("b") or m.group("c"))
        for p in found:
            if p and not p.startswith("-"):
                out.append(os.path.normpath(os.path.join(cwd, p)) if cwd and not os.path.isabs(p) else p)
    return out


_INTERP = re.compile(r'python3?(?:\.\d+)?|bash|sh|zsh|dash|node|ruby|perl|deno|bun|tsx|ts-node')


def run_files(command: str) -> tuple[list[str], list[str]]:
    """(scripts, patches): files an opaque command runs or applies, for the gate to read."""
    scripts: list[str] = []
    patches: list[str] = []
    prev: list[str] = []
    for seg in segments(command):
        argv = _strip_prefix(seg.argv)
        if argv:
            prog = os.path.basename(argv[0])
            rest = argv[1:]
            if _INTERP.fullmatch(prog):
                skip = False
                for a in rest:
                    if skip:
                        skip = False
                        continue
                    if a in ("-c", "-e", "-m"):
                        break
                    if a.startswith("-"):
                        skip = a in ("-W", "-X")
                        continue
                    scripts.append(a)
                    break
            elif argv[0].startswith(("./", "/", "~/")) or re.search(r'\.(?:sh|py|js|rb|pl)$', argv[0]):
                scripts.append(argv[0])
            is_apply = prog == "git" and rest[:1] == ["apply"]
            if is_apply or prog == "patch":
                files = [a for a in (rest[1:] if is_apply else []) if not a.startswith("-")]
                if prog == "patch":
                    for i, a in enumerate(rest):
                        if a in ("-i", "--input") and i + 1 < len(rest):
                            files.append(rest[i + 1])
                        elif a.startswith("--input="):
                            files.append(a.split("=", 1)[1])
                if seg.stdin:
                    files.append(seg.stdin)
                if not files and prev and os.path.basename(prev[0]) == "cat":
                    files += [a for a in prev[1:] if not a.startswith("-")]
                patches += files
        prev = argv
    return scripts, patches


def has_opaque_segment(command: str) -> bool:
    for seg in _SEGMENT_SPLIT.split(command[:MAX_PARSE_CHARS]):
        if _OPAQUE.search(seg) and not _READONLY.match(seg):
            return True
    return False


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
        if {"sed_inplace", "perl_inplace", "git_worktree", "py_write", "node_write"} & set(hits):
            paths += [p for p in _target_args(command) if not _is_non_source(p)]
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    # per segment too: `echo hi; python fix.py` starts read-only but runs a script (review 2026-11-30)
    if (_OPAQUE.search(command) and not _READONLY.match(command)) or has_opaque_segment(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
