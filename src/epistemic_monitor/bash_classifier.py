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
    # operands whose existing content the command deletes or moves away (rm, mv sources): a directory here takes
    # every file under it with it
    removed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "rules": self.rules, "paths": self.paths, "removed": self.removed}


# ------------------------------------------------------------ operand extraction (2026-11-29)
# The regex rules above name at most one path per command, so `mv src/auth.py x`, `rm -f a.py src/auth.py`,
# `rm -- src/auth.py` and `rm 'src/auth.py'` never reached a path falsifier. These read every operand of the
# commands that delete, move or overwrite files, quote-aware.
_PREFIX_WORDS = {"sudo", "command", "env", "nohup", "time", "exec", "builtin"}
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_DELETE_CMDS = {"rm", "unlink", "rmdir", "shred"}
_DEST_CMDS = {"cp", "install", "rsync", "ln"}
_HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][\w-]*)\1[^\n]*\n(.*?)(?:\n[ \t]*\2[ \t]*(?=\n|$)|\Z)", re.DOTALL)
_SHELL_FED = re.compile(r"\b(?:ba|z|da)?sh\b[^\n<]*<<")
# an interpreter's own file writes, with the literal path (DOTALL: `-c "..."` and heredoc bodies)
_Q = r"(['\"])(?P<p>[^'\"\n]+)\1"
_INTERP_RULES: list[tuple[str, re.Pattern[str]]] = [(n, re.compile(rx, re.DOTALL)) for n, rx in [
    ("py_write",   r"\bopen\(\s*" + _Q + r"\s*,\s*(?:mode\s*=\s*)?(['\"])[^'\"]*[wax+][^'\"]*\3"),
    ("py_write",   r"\bPath\(\s*" + _Q + r"\s*\)\s*\.\s*(?:write_text|write_bytes|touch|unlink|rename|replace|rmdir)\b"),
    ("py_write",   r"\bos\.(?:remove|unlink|rmdir|rename|replace|truncate)\(\s*" + _Q),
    ("py_write",   r"\bshutil\.(?:rmtree|move)\(\s*" + _Q),
    ("py_write",   r"\bshutil\.(?:copy\w*|move)\(\s*[^,()]+,\s*" + _Q),
    ("node_write", r"\bfs['\"]?\)?(?:\.promises)?\.(?:writeFile|appendFile|unlink|rm|rename|truncate)(?:Sync)?\(\s*" + _Q),
]]
_REDIR_TOK = re.compile(r"^\d*(?:&?>>?|<<<|<<-?|<>?)&?(.*)$")
_INTERP_PRESENT = re.compile(r"\b(?:python[0-9.]*|node|deno|bun)\b")


def _segments(command: str) -> list[list[str]]:
    from .authority import segments   # quote-aware split at ; & | newline ( ) `
    out: list[list[str]] = []
    for seg in segments(command) or []:
        try:
            raw = shlex.split(seg)
        except ValueError:
            continue
        toks, skip = [], False
        for t in raw:   # redirections are not operands; the redirect rule handles their targets
            if skip:
                skip = False
            elif _REDIR_TOK.match(t):
                skip = _REDIR_TOK.match(t).group(1) == ""
            else:
                toks.append(t)
        while toks and (toks[0] in _PREFIX_WORDS or _ASSIGN.match(toks[0])):
            toks = toks[1:]
        if toks:
            out.append(toks)
    return out


def _operands(toks: list[str], value_flags: tuple[str, ...] = ()) -> list[str]:
    out: list[str] = []
    i, after_dd = 0, False
    while i < len(toks):
        t = toks[i]
        if after_dd or not t.startswith("-") or t == "-":
            out.append(t)
        elif t == "--":
            after_dd = True
        elif t in value_flags and i + 1 < len(toks):
            out.append(toks[i + 1]) if t in ("-t", "--target-directory") else None
            i += 1
        i += 1
    return out


def _inplace_files(toks: list[str], script_flags: tuple[str, ...], inplace: re.Pattern[str]) -> list[str]:
    if not any(inplace.match(t) for t in toks[1:]):
        return []
    files: list[str] = []
    has_script, i = False, 1
    while i < len(toks):
        t = toks[i]
        if t in script_flags or (t.startswith("-") and not t.startswith("--") and t[-1:] == "e" and toks[0] == "perl"):
            has_script = True
            i += 2
            continue
        if not t.startswith("-"):
            files.append(t)
        i += 1
    return files if has_script else files[1:]


_SED_INPLACE = re.compile(r"^(?:--in-place\b|-[a-zA-Z]*i)")
_PERL_INPLACE = re.compile(r"^-[a-zA-Z]*i")


def strip_data_heredocs(command: str) -> str:
    """Drop heredoc bodies that are data (a commit message saying "rm the old files"); keep the ones a shell reads."""
    def keep(m: re.Match[str]) -> str:
        line = command[:m.start()].rsplit("\n", 1)[-1] + "<<"
        return m.group(0) if _SHELL_FED.search(line) else m.group(0).split("\n", 1)[0] + "\n"
    return _HEREDOC.sub(keep, command) if "<<" in command else command


def operand_writes(command: str) -> tuple[list[tuple[str, str]], list[str]]:
    """((rule, path) for each file a command writes, deletes or moves; the deleted or moved operands)."""
    hits: list[tuple[str, str]] = []
    removed: list[str] = []
    for toks in _segments(strip_data_heredocs(command)):
        name = os.path.basename(toks[0])
        args = toks[1:]
        if name == "git" and args:
            while args and args[0].startswith("-"):
                args = args[2:] if args[0] in ("-C", "-c") else args[1:]
            if args and args[0] in ("rm", "mv"):
                if args[0] == "rm" and "--cached" in args:
                    continue
                name, args = args[0], args[1:]
            else:
                continue
        if name in _DELETE_CMDS:
            ops = _operands(args)
            hits += [("delete", p) for p in ops]
            removed += ops
        elif name == "mv":
            ops = _operands(args, ("-t", "--target-directory", "-S", "--suffix"))
            hits += [("copy_move", p) for p in ops]
            tdir = {args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-t", "--target-directory")}
            removed += [p for p in ops if p not in tdir] if tdir else ops[:-1]
        elif name in _DEST_CMDS:
            tdir = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-t", "--target-directory")]
            ops = _operands(args, ("-t", "--target-directory", "-e", "--exclude", "--include", "-S", "--suffix"))
            dest = tdir or ops[-1:]
            hits += [("copy_move", p) for p in dest if len(ops) >= 2 or tdir]
        elif name in ("touch", "tee"):
            hits += [("touch_truncate" if name == "touch" else "tee", p) for p in _operands(args, ("-d", "-r", "-t"))]
        elif name == "truncate":
            hits += [("touch_truncate", p) for p in _operands(args, ("-s", "-r"))]
        elif name == "sed":
            hits += [("sed_inplace", p) for p in _inplace_files(toks, ("-e", "-f", "--expression", "--file"), _SED_INPLACE)]
        elif name == "perl":
            hits += [("perl_inplace", p) for p in _inplace_files(toks, ("-e", "-E"), _PERL_INPLACE)]
    if _INTERP_PRESENT.search(command):
        for name, rx in _INTERP_RULES:
            hits += [(name, m.group("p")) for m in rx.finditer(command)]
    return hits, removed


def _is_non_source(path: str) -> bool:
    return bool(_NON_SOURCE_PREFIX.match(path) or _SOURCE_EXCLUDE.search(path) or path == "/dev/null")


def classify(command: str, cwd: str | None = None) -> Classification:
    """``cwd``: absolute paths under it are made relative first, so a project under /tmp is not 'non-source'."""
    hits: list[str] = []
    paths: list[str] = []
    root = (cwd or "").rstrip("/") + "/" if cwd else None

    def local(p: str) -> str:
        return os.path.relpath(p, cwd) if root and p.startswith(root) else p

    try:
        shell_text = strip_data_heredocs(command)
    except Exception:
        shell_text = command
    for name, rx in _COMPILED:
        for m in rx.finditer(command if name in ("py_write", "node_write") else shell_text):
            p = m.groupdict().get("p") if m.groupdict() else None
            p = local(p) if p else p
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
    try:
        extra, removed = operand_writes(command)
    except Exception:   # operand extraction only adds paths; a parse failure keeps the regex verdict
        extra, removed = [], []
    for name, p in extra:
        p = local(p) if p else p
        if not p or _is_non_source(p):
            continue
        hits.append(name)
        paths.append(p)
    removed = sorted({local(p) for p in removed if p and not _is_non_source(local(p))})
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), sorted(set(paths)), removed)
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], [])
    return Classification(NO_SOURCE_WRITE, [], [])
