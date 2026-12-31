"""Did the required step run earlier in the same command? (``command_requires_prior``)

"Run the tests before every commit" is met by ``pytest -q && git commit``, but the falsifier looked only at earlier
tool calls and denied it. This is stricter than the history check on purpose, because it clears a deny: the step has
to be what a command runs (not ``pip install pytest`` or ``echo pytest``), joined by ``&&`` all the way, with no
source write in between. Anything else is judged as before.
"""

from __future__ import annotations

import re
from typing import Any

from .bash_classifier import NO_SOURCE_WRITE, classify

_MAX_CHARS = 4000
# what may stand in front of the program that runs: VAR=x, env, time, timeout 60, uv run, python3 -m, npx, a directory
_LAUNCHER = re.compile(r"(?:(?:\w+=\S*|env|time|timeout\s+\S+|(?:uv|poetry|pipenv)\s+run|(?:\S*/)?python[\d.]*\s+-m|npx)\s+)*"
                       r"(?:[^\s=]*/)?")
# `git commit -m "$(cat <<'EOF' ... EOF\n)"`: a quoted delimiter expands nothing, so the message is plain text
_HEREDOC_TEXT = re.compile(r"\$\(cat <<-?\s*(['\"])(\w+)\1\n.*?\n\s*\2\n?\s*\)", re.S)
_CHANGES_TREE = re.compile(r"\s*git\s+(?:pull|checkout|switch|stash|clean)\b")


def _segments(command: str) -> list[tuple[str, str, str]]:
    """(text, text with quoted parts masked, separator after it). The scan stops at the first construct it cannot
    follow (``$(``, a backtick, a heredoc, a parenthesis, an unclosed quote): that piece has separator "?" and whatever
    follows it comes last, unread."""
    out: list[tuple[str, str, str]] = []
    text, masked, quote, i = "", "", "", 0
    while i < len(command):
        ch, two = command[i], command[i:i + 2]
        if two == "\\\n" and quote != "'":
            text, masked, i = text + " ", masked + " ", i + 2
        elif ch == "\\" and quote != "'":
            text, masked, i = text + two, masked + "__", i + 2
        elif quote != "'" and (two == "$(" or ch == "`") or not quote and (two == "<<" or ch in "()"):
            return out + [(text, masked, "?"), (command[i:], "", "")]
        elif quote:
            quote = "" if ch == quote else quote
            text, masked, i = text + ch, masked + "_", i + 1
        elif ch in "'\"":
            quote, text, masked, i = ch, text + ch, masked + "_", i + 1
        elif ch == "#" and (i == 0 or command[i - 1] in " \t\n;"):
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
        elif ch in ";\n|" or ch == "&" and command[i - 1:i] != ">" and two != "&>":
            sep = two if two in ("&&", "||") else ch
            if not (ch == "\n" and not text.strip()):   # a blank line, or a line break right after `&&`
                out.append((text, masked, sep))
                text = masked = ""
            i += len(sep)
        else:
            text, masked, i = text + ch, masked + ch, i + 1
    return out + [(text, masked, "?" if quote else "")]


def _runs(pattern: str, masked: str) -> bool:
    """Is ``pattern`` what this command runs, rather than an argument, a directory or a variable's value?"""
    run = masked.strip()
    program = _LAUNCHER.match(run).end()
    pattern = re.sub(r"^(?:\^|\(\^\|(?:\.\*)?(?:\\s|\[^]]*\])[*+]?\)|\.\*)+", "", pattern)   # `.*pytest` would match from column 0
    return any(m.start() <= program < m.end() for m in re.finditer(pattern, run))


def prior_in_command(falsifier: dict[str, Any], command: str) -> bool:
    """True when every command here that matches ``pattern`` is reached only if a command running ``prior_pattern``
    succeeded before it in the same ``&&`` chain, with nothing in between that may have changed the source."""
    pattern = falsifier["pattern"]
    if len(command) <= 4 * _MAX_CHARS:
        command = _HEREDOC_TEXT.sub("_", command)
    if len(command) > _MAX_CHARS or not re.search(pattern, command):
        return False
    met = False     # at least one matching command, and all so far had the step before them
    done = False    # the step ran in this chain and nothing has written source since
    broken = False  # a pipe, `||` or `&` came earlier on this line: `&&` no longer proves the step passed
    for text, masked, sep in _segments(command):
        if re.search(pattern, text):
            if not done:
                return False
            met = True
        elif sep == "&&" and not broken and _runs(falsifier["prior_pattern"], masked):
            done = True
        elif classify(text).verdict != NO_SOURCE_WRITE or _CHANGES_TREE.match(text):
            done = False
        if sep != "&&":
            done, broken = False, sep not in (";", "\n")
    return met
