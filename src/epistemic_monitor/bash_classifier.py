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
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# wrappers that run the next word as the command, with the flags that take a value
_WRAPPERS: dict[str, set[str]] = {
    "sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-U", "-r", "-t"}, "doas": {"-u", "-C"},
    "env": {"-u", "-C", "-S", "--unset", "--chdir"}, "nice": {"-n", "--adjustment"}, "ionice": {"-c", "-n", "-p"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"}, "stdbuf": {"-i", "-o", "-e"},
    "nohup": set(), "time": set(), "command": set(), "exec": set(), "builtin": set(),
}
_KEYWORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "fi", "done", "time"}
_DELETE_CMDS = {"rm", "unlink", "rmdir", "shred"}
_DEST_CMDS = {"cp", "install", "rsync", "ln"}
_INTERPRETERS = re.compile(r"^(?:python[0-9.]*|pypy[0-9.]*|node|deno|bun)$")
_HEREDOC_OPEN = re.compile(r"(?<!<)<<(?!<)-?\s*(['\"]?)([A-Za-z_][\w-]*)\1")
# a heredoc whose body is only data: `cat <<EOF` alone on its line (inside `$(` for a commit message), or
# `git commit -F - <<EOF`, with nothing after the delimiter but closing `)` / quotes
_DATA_OPENER = re.compile(r"(?:^|\$\(|[;&(]\s*)\s*(?:cat|git\s+commit\b[^<|;&]*-F\s*-)\s*<<-?\s*(['\"]?)([A-Za-z_][\w-]*)\1\s*\)?\s*['\"]?\s*$")
_REDIR_TOK = re.compile(r"^\d*(?:&?>>?|<<<|<<-?|<>?)&?(.*)$")
_GLOB_LEAD = re.compile(r"^[*?\[]")
# an interpreter's own file writes, with the literal path; optional r/b/f/u prefix and shell-escaped quotes
_Q = r"[rRbBfFuU]{0,2}\\?(['\"])(?P<p>[^'\"\\\n]+)\\?\1"
_INTERP_RULES: list[tuple[str, bool, re.Pattern[str]]] = [(n, rem, re.compile(rx, re.DOTALL)) for n, rem, rx in [
    ("py_write",   False, r"\bopen\(\s*" + _Q + r"\s*,\s*(?:mode\s*=\s*)?\\?(['\"])[^'\"]*[wax+][^'\"]*\\?\3"),
    ("py_write",   False, r"\bPath\(\s*" + _Q + r"\s*\)\s*\.\s*(?:write_text|write_bytes|touch)\b"),
    ("py_write",   True,  r"\bPath\(\s*" + _Q + r"\s*\)\s*\.\s*(?:unlink|rename|replace|rmdir)\b"),
    ("py_write",   True,  r"\bos\.(?:remove|unlink|rmdir|removedirs|rename|replace)\(\s*" + _Q),
    ("py_write",   False, r"\bos\.truncate\(\s*" + _Q),
    ("py_write",   True,  r"\bshutil\.(?:rmtree|move)\(\s*" + _Q),
    ("py_write",   False, r"\bshutil\.(?:copy\w*|move)\(\s*[^,()]+,\s*" + _Q),
    ("node_write", False, r"\bfs['\"]?\)?(?:\.promises)?\.(?:writeFile|appendFile|truncate)(?:Sync)?\(\s*" + _Q),
    ("node_write", True,  r"\bfs['\"]?\)?(?:\.promises)?\.(?:unlink|rm|rmdir|rename)(?:Sync)?\(\s*" + _Q),
]]
_SED_INPLACE = re.compile(r"^(?:--in-place\b|-[nErsuz]*i)")
_PERL_INPLACE = re.compile(r"^-[aln0psw]*i")


def split_heredocs(command: str) -> tuple[str, list[tuple[str, str]]]:
    """(the command with data heredoc bodies removed, [(opener line, body)] for every heredoc).

    A body is dropped only when its opener is a bare ``cat <<EOF`` (or ``git commit -F - <<EOF``) with nothing after
    the delimiter: a commit message saying "rm the old files". Anything piped, fed to a shell, ssh or xargs, or a
    ``<<`` inside quotes on a line, is kept and scanned as before. A body without its terminator is kept."""
    if "<<" not in command:
        return command, []
    lines = command.split("\n")
    out: list[str] = []
    bodies: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        m = _HEREDOC_OPEN.search(line)
        if not m:
            continue
        delim = m.group(2)
        end = next((j for j in range(i, len(lines)) if re.match(r"^\s*" + re.escape(delim) + r"(?![\w-])", lines[j])), None)
        if end is None:
            continue
        body = "\n".join(lines[i:end])
        bodies.append((line, body))
        if _DATA_OPENER.search(line):
            i = end          # drop the body; the terminator line (which may carry `)" && ...`) is kept
        # otherwise the body lines are appended as shell text on the next iterations
    return "\n".join(out), bodies


def _strip_wrappers(toks: list[str]) -> list[str]:
    changed = True
    while toks and changed:
        changed = False
        while toks and (toks[0] in _KEYWORDS or _ASSIGN.match(toks[0])):
            toks, changed = toks[1:], True
        if toks and os.path.basename(toks[0]) in _WRAPPERS:
            vflags = _WRAPPERS[os.path.basename(toks[0])]
            name = os.path.basename(toks[0])
            toks, changed = toks[1:], True
            while toks and (toks[0].startswith("-") or (name == "env" and _ASSIGN.match(toks[0]))):
                toks = toks[2:] if toks[0] in vflags else toks[1:]
            if name == "timeout" and toks:
                toks = toks[1:]   # the duration
    return toks


def _segments(command: str) -> list[tuple[str, list[str]]]:
    from .authority import segments   # quote-aware split at ; & | newline ( ) `
    out: list[tuple[str, list[str]]] = []
    for seg in segments(command) or []:
        try:
            raw = shlex.split(seg)
        except ValueError:
            continue
        toks: list[str] = []
        skip = False
        for t in raw:   # redirections are not operands; the redirect rule handles their targets
            if skip:
                skip = False
                continue
            m = _REDIR_TOK.match(t)
            if m:
                skip = m.group(1) == ""
            else:
                toks.append(t)
        toks = _strip_wrappers(toks)
        if toks:
            out.append((seg, toks))
    return out


def _long_value(t: str, names: tuple[str, ...]) -> str | None:
    for n in names:
        if t.startswith(n + "="):
            return t[len(n) + 1:]
    return None


def _operands(toks: list[str], value_flags: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """(operands, -t / --target-directory values)."""
    ops: list[str] = []
    tdir: list[str] = []
    i, after_dd = 0, False
    while i < len(toks):
        t = toks[i]
        if after_dd or not t.startswith("-") or t == "-":
            ops.append(t)
        elif t == "--":
            after_dd = True
        elif (v := _long_value(t, ("--target-directory",))) is not None:
            tdir.append(v)
        elif t in value_flags and i + 1 < len(toks):
            if t in ("-t", "--target-directory"):
                tdir.append(toks[i + 1])
            i += 1
        i += 1
    return ops, tdir


def _inplace_files(toks: list[str], script_flags: tuple[str, ...], inplace: re.Pattern[str]) -> list[str]:
    if not any(inplace.match(t) for t in toks[1:]):
        return []
    files: list[str] = []
    has_script, i = False, 1
    while i < len(toks):
        t = toks[i]
        if t in script_flags or (toks[0] == "perl" and re.match(r"^-[aln0psw]*[eE]$", t)):
            has_script = True
            i += 2
            continue
        if not t.startswith("-"):
            files.append(t)
        i += 1
    return files if has_script else files[1:]


def _into(dest: str, sources: list[str], cwd: str | None) -> list[str]:
    """A destination that is a directory receives ``dest/<basename>`` of each source."""
    is_dir = dest.endswith("/") or (cwd is not None and os.path.isdir(os.path.join(cwd, os.path.expanduser(dest))))
    if not is_dir:
        return [dest]
    return [dest] + [os.path.join(dest, os.path.basename(s.rstrip("/"))) for s in sources if s]


def operand_writes(command: str, cwd: str | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """((rule, path) for each file a command writes, deletes or moves; the deleted or moved operands)."""
    hits: list[tuple[str, str]] = []
    removed: list[str] = []
    text, bodies = split_heredocs(command)
    interp_text: list[str] = []
    for seg, toks in _segments(text):
        name = os.path.basename(toks[0])
        args = toks[1:]
        if _INTERPRETERS.match(name):
            interp_text.append(seg)
            continue
        if name == "git" and args:
            while args and args[0].startswith("-"):
                args = args[2:] if args[0] in ("-C", "-c") else args[1:]
            if not args or args[0] not in ("rm", "mv") or (args[0] == "rm" and "--cached" in args):
                continue
            name, args = args[0], args[1:]
        if name in _DELETE_CMDS:
            ops, _ = _operands(args)
            hits += [("delete", p) for p in ops]
            removed += ops
        elif name == "mv":
            ops, tdir = _operands(args, ("-t", "--target-directory", "-S", "--suffix"))
            if tdir:
                srcs, dests = ops, tdir
            else:
                srcs, dests = ops[:-1], ops[-1:]
            removed += srcs
            hits += [("copy_move", p) for p in srcs]
            for d in dests:
                hits += [("copy_move", p) for p in _into(d, srcs, cwd)]
        elif name in _DEST_CMDS:
            ops, tdir = _operands(args, ("-t", "--target-directory", "-e", "--exclude", "--include", "-S", "--suffix"))
            if tdir:
                srcs, dests = ops, tdir
            elif len(ops) >= 2:
                srcs, dests = ops[:-1], ops[-1:]
            else:
                continue
            for d in dests:
                hits += [("copy_move", p) for p in _into(d, srcs, cwd)]
        elif name in ("touch", "tee"):
            hits += [("touch_truncate" if name == "touch" else "tee", p) for p in _operands(args, ("-d", "-r", "-t"))[0]]
        elif name == "truncate":
            hits += [("touch_truncate", p) for p in _operands(args, ("-s", "-r"))[0]]
        elif name == "sed":
            hits += [("sed_inplace", p) for p in _inplace_files(toks, ("-e", "-f", "--expression", "--file"), _SED_INPLACE)]
        elif name == "perl":
            hits += [("perl_inplace", p) for p in _inplace_files(toks, ("-e", "-E"), _PERL_INPLACE)]
    # interpreter writes: only in an interpreter's own arguments (`-c "..."`) and in heredocs fed to one
    for opener, body in bodies:
        toks = next((t for _s, t in _segments(opener.split("<<", 1)[0])), [])
        if toks and _INTERPRETERS.match(os.path.basename(toks[0])):
            interp_text.append(body)
    joined = "\n".join(interp_text)
    if joined:
        for name, rem, rx in _INTERP_RULES:
            for m in rx.finditer(joined):
                hits.append((name, m.group("p")))
                if rem:
                    removed.append(m.group("p"))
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
        shell_text = split_heredocs(command)[0]
    except Exception:
        shell_text = command
    for name, rx in _COMPILED:
        for m in rx.finditer(shell_text):
            p = m.groupdict().get("p") if m.groupdict() else None
            p = local(p) if p else p
            if p and _is_non_source(p):
                continue
            hits.append(name)
            if p:
                paths.append(p)
    try:
        extra, removed = operand_writes(command, cwd)
    except Exception:   # operand extraction only adds paths; a parse failure keeps the regex verdict
        extra, removed = [], []
    for name, p in extra:
        p = local(p) if p else p
        if not p or _is_non_source(p):
            continue
        if not _GLOB_LEAD.match(p):   # `rm -f *.log` names paths for the falsifiers but keeps its old verdict
            hits.append(name)
        paths.append(p)
    removed = sorted({local(p) for p in removed if p and not _is_non_source(local(p))})
    paths = sorted(set(paths))
    if hits:
        return Classification(WRITES_SOURCE, sorted(set(hits)), paths, removed)
    if _OPAQUE.search(command) and not _READONLY.match(command):
        return Classification(UNKNOWN, ["opaque"], paths, removed)
    return Classification(NO_SOURCE_WRITE, [], paths, removed)
