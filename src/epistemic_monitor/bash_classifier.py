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
    ("sed_inplace",    r'\bsed\s[^;&|\n]*?(?<=\s)(?:-[a-zA-Z]*i|--in-place)\b'),
    ("perl_inplace",   r'\bperl\s[^;&|\n]*?(?<=\s)-[a-zA-Z]*i\b'),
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
    # A file named by a string literal in a write call, anywhere in the command (so a `python - <<PY` or `ruby -e`
    # body counts too). Gives the in-place and inline-script detours the path an Edit of the same file would carry
    # (arXiv 2611.37500; probe 2026-12-16: `sed -i`, `python -c open(..,'w')` and pathlib writes had no path).
    ("literal_write",  r'\bopen\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]\s*,\s*[\'"][wax]\+?b?[\'"]'),
    ("literal_write",  r'\bPath\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]\s*\)\s*\.(?:write_text|write_bytes|unlink|open\(\s*[\'"][wax])'),
    ("literal_write",  r'\b(?:writeFileSync|writeFile|appendFileSync|File\.write)\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]'),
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


_SEGMENT_END = re.compile(r'[;&|\n]')
# options that take the next word as their value; the script itself is the first bare word unless -e/-f gave it
_ARG_OPTS = {"sed": {"-e", "-f", "--expression", "--file", "-l", "--line-length"},
             "perl": {"-e", "-E", "-I", "-M", "-m", "-x", "-0"}}


def _segment_words(command: str, start: int) -> list[str]:
    """The shell words of the simple command that starts at ``start``, up to the first separator or redirection."""
    m = _SEGMENT_END.search(command, start)
    seg = command[start: m.start() if m else len(command)]
    try:
        words = shlex.split(seg)
    except ValueError:
        words = seg.split()
    out = []
    for w in words:
        if w[:1] in "<>" or re.match(r'\d?>', w):
            break
        out.append(w)
    return out


def _operand_paths(rule: str, command: str, start: int) -> list[str]:
    """File operands of an in-place editor or `git checkout/restore -- <paths>`, which the rule regexes cannot
    capture: they follow a script of arbitrary shape. Without them the path scope and the path falsifiers of an
    entry never see a `sed -i` of the very file an Edit was denied on (probe 2026-12-16)."""
    words = _segment_words(command, start)
    if rule == "git_worktree":
        if "--" in words:
            return words[words.index("--") + 1:]
        if len(words) > 2 and words[1] == "restore":
            return [w for w in words[2:] if not w.startswith("-")]
        return []
    prog = "sed" if rule == "sed_inplace" else "perl"
    arg_opts, script_given, script_seen, skip, files = _ARG_OPTS[prog], False, False, False, []
    for w in words[1:]:
        if skip:
            skip = False
            continue
        if w == "--":
            continue
        if w.startswith("-") and len(w) > 1:
            if w.startswith("-i") or w.startswith("--in-place") or (prog == "perl" and "i" in w and not w.startswith("--")
                                                                     and w not in arg_opts and not re.search(r'[eE]$', w)):
                continue
            if w in arg_opts:
                skip = True
            if w in ("-e", "-E", "-f", "--expression", "--file") or (prog == "perl" and re.match(r'^-[a-zA-Z]*[eE]$', w)):
                script_given, skip = True, True
            elif prog == "sed" and (w.startswith("--expression=") or w.startswith("--file=")):
                script_given = True
            continue
        if not script_given and not script_seen:
            script_seen = True
            continue
        files.append(w)
    return files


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
            if name in ("sed_inplace", "perl_inplace", "git_worktree"):
                paths.extend(o for o in _operand_paths(name, command, m.start()) if not _is_non_source(o))
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
