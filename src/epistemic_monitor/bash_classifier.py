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


# ---- token-level rules (review 2026-12-16): in-place editors, inline-script writes and `git checkout/restore`.
# These run on the shell words of each simple command, quote-aware, so text inside a quoted script, a commit message,
# an echo or a grep pattern is never read as a command or an operand. They give the detours of arXiv 2611.37500
# (`sed -i`, `python -c open(..,'w')`, pathlib in a heredoc) the path an Edit of the same file would carry.
_HEREDOC = re.compile(r'(?<!<)<<-?(?!<)\s*([\'"]?)([A-Za-z_][A-Za-z0-9_]*)\1')
_INTERP = re.compile(r'^(?:.*/)?(?:python[0-9.]*|node|nodejs|ruby|perl|deno|bun|php)$')
_SHELLS = re.compile(r'^(?:.*/)?(?:ba|z|da)?sh$')
_PREFIX_WORDS = {"sudo", "env", "nohup", "time", "command", "exec", "nice"}
_LITERAL_WRITES = [
    re.compile(r'\bopen\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]\s*,\s*[\'"][wax]\+?b?[\'"]'),
    re.compile(r'\bPath\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]\s*\)\s*\.(?:write_text|write_bytes|unlink|open\(\s*[\'"][wax])'),
    re.compile(r'\b(?:writeFileSync|writeFile|appendFileSync|File\.write)\(\s*[\'"](?P<p>[^\'"\s]+)[\'"]'),
]
_NOT_OPERAND = {"{}", "+", ";", "\\;"}


def _split_simple(line: str) -> list[str]:
    """Split one line on `;`, `&` and `|` outside quotes."""
    out, cur, quote, i = [], [], "", 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\" and quote == '"' and i + 1 < len(line):
                cur.append(line[i:i + 2])
                i += 2
                continue
            if c == quote:
                quote = ""
        elif c == "\\" and i + 1 < len(line):
            cur.append(line[i:i + 2])
            i += 2
            continue
        elif c in "'\"":
            quote = c
        elif c in ";&|":
            out.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    out.append("".join(cur))
    return [x for x in out if x.strip()]


def _units(command: str) -> list[tuple[str, str | None]]:
    """(text, heredoc header line or None). A heredoc body is its own unit, tied to the line that opened it."""
    lines, out, i = command.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        out.append((line, None))
        i += 1
        for m in _HEREDOC.finditer(line):
            body = []
            while i < len(lines) and lines[i].strip() != m.group(2):
                body.append(lines[i])
                i += 1
            i += 1
            out.append(("\n".join(body), line))
    return out


def _words(segment: str) -> list[str]:
    try:
        words = shlex.split(segment)
    except ValueError:
        return []
    out = []
    for w in words:
        if w and (w[0] in "<>" or re.match(r'^\d?>', w)):
            break
        out.append(w)
    while out and (out[0] in _PREFIX_WORDS or re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', out[0])):
        out = out[1:]
    return out


def _program_starts(words: list[str]) -> list[int]:
    """Indexes where a program name sits: the command itself, after `xargs [opts]`, after `-exec`/`-execdir`."""
    starts = [0] if words else []
    if words and words[0] == "xargs":
        k = 1
        while k < len(words) and words[k].startswith("-"):
            k += 2 if words[k] in ("-I", "-n", "-P", "-d", "-L", "-s", "-E") else 1
        starts.append(k)
    starts += [k + 1 for k, w in enumerate(words) if w in ("-exec", "-execdir", "-ok")]
    return [k for k in starts if k < len(words)]


def _inplace_operands(prog: str, args: list[str]) -> list[str] | None:
    """File operands of `sed`/`perl` when it edits in place, else None."""
    inplace, script_given, script_seen, files, k, opts_done = False, False, False, [], 0, False
    while k < len(args):
        w = args[k]
        k += 1
        if not opts_done and w == "--":
            opts_done = True
            continue
        if not opts_done and w.startswith("-") and len(w) > 1:
            if prog == "sed":
                if w.startswith("--in-place") or re.match(r'^-[nrEsuzl]*i', w):
                    inplace = True
                    if w == "-i" and k < len(args) and args[k] == "":  # BSD: -i ''
                        k += 1
                elif w in ("-e", "-f", "--expression", "--file"):
                    script_given, k = True, k + 1
                elif w.startswith(("--expression=", "--file=")):
                    script_given = True
                elif w in ("-l", "--line-length"):
                    k += 1
            else:
                cluster = w[1:]
                if "i" in cluster and not w.startswith("--"):
                    inplace = True
                    cluster = cluster[:cluster.index("i")]  # the rest is the backup extension
                if cluster.endswith(("e", "E")):
                    script_given, k = True, k + 1
                elif w in ("-I", "-M", "-m", "-x"):
                    k += 1
            continue
        if w in _NOT_OPERAND:
            continue
        if not script_given and not script_seen:
            script_seen = True
            continue
        files.append(w)
    return files if inplace else None


def _git_operands(args: list[str]) -> list[str]:
    k = 0
    while k < len(args) and args[k].startswith("-"):  # git -C dir -c k=v ...
        k += 2 if args[k] in ("-C", "-c") else 1
    if k >= len(args) or args[k] not in ("checkout", "restore"):
        return []
    sub, rest = args[k], args[k + 1:]
    if "--" in rest:
        before, after = rest[:rest.index("--")], rest[rest.index("--") + 1:]
    else:
        before, after = rest, []
    if sub == "checkout":
        return after
    if any(w in ("--staged", "-S") for w in before) and not any(w in ("--worktree", "-W") for w in before):
        return []  # index only
    files, k = [], 0
    while k < len(before):
        w = before[k]
        k += 1
        if w in ("-s", "--source"):
            k += 1
        elif not w.startswith("-"):
            files.append(w)
    return files + after


def _token_rules(command: str) -> tuple[list[str], list[str]]:
    hits: list[str] = []
    paths: list[str] = []
    for text, header in _units(command):
        if header is None:
            segments = _split_simple(text)
            words_of = [_words(seg) for seg in segments]
            for seg, words in zip(segments, words_of):
                for k in _program_starts(words):
                    prog = words[k].rsplit("/", 1)[-1]
                    if prog in ("sed", "perl"):
                        ops = _inplace_operands(prog, words[k + 1:])
                        if ops is not None:
                            hits.append(f"{prog}_inplace")
                            paths += ops
                    elif prog == "git":
                        paths += _git_operands(words[k + 1:])
                if words and _INTERP.match(words[0]) and any(f in words for f in ("-c", "-e", "-E", "-r")):
                    for rx in _LITERAL_WRITES:
                        for m in rx.finditer(seg):
                            hits.append("literal_write")
                            paths.append(m.group("p"))
        else:
            leads = [w[0] for w in (_words(seg) for seg in _split_simple(header)) if w]
            if any(_INTERP.match(x) for x in leads):
                for rx in _LITERAL_WRITES:
                    for m in rx.finditer(text):
                        hits.append("literal_write")
                        paths.append(m.group("p"))
            elif any(_SHELLS.match(x) for x in leads):
                h, p = _token_rules(text)
                hits += h
                paths += p
    return hits, paths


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
    t_hits, t_paths = _token_rules(command)
    hits += t_hits
    paths += [p for p in t_paths if p and not _is_non_source(p)]
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)))
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
