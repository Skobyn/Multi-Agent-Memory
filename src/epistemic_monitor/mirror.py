"""The ledger block in Claude Code's auto-memory index (``MEMORY.md``).

The file belongs to the user and to Claude, who both edit it; only the block is ours. Claude Code strips HTML
comments before it loads the file, so an agent that rewrites the index from what it was shown drops our markers
without knowing they exist (review 2027-01-01, idea B). Hence:

- a marker counts only as a whole line, and only a start line closed by the next end line is a block;
- anything else that is removed must be a line in the monitor's own rendered format. Other text is never touched;
- the whole file stays well under the load limit (200 lines or 25 KB): a block that does not fit says what it left
  out, and one with no room for a single entry is not written.

Pure text in, text out; ``hooks._mirror_memory_md`` does the file handling.
"""
from __future__ import annotations

import re

START, END = "<!-- epistemic-monitor:start -->", "<!-- epistemic-monitor:end -->"
# Claude Code asks for an index of under 140 lines once it is over the limit, and reminds near it. Filling the file up
# to the limit would have Claude trim it and the monitor fill it again.
MAX_BLOCK_LINES, MAX_FILE_LINES, MAX_FILE_BYTES = 40, 140, 18_000

_HEADING = "## Active decisions (epistemic monitor)"
_PREAMBLE = "These entries were recorded earlier in this project and are not overridable"
_ENTRY = re.compile(r"^- \*\*[DCPKR]-\d{4,}\*\* \[(?:decision|constraint|premise|commitment|process), "
                    r"(?:user|agent|summary|hook)(?: \(confirmed\))?\]")
_COUNT = re.compile(r"^\d+ (?:not shown \(pin cap\): |more recorded, not shown here)")


def _key(line: str) -> str:
    return line.strip("\r \t")


def strip_block(text: str) -> str:
    """``text`` without the monitor's block(s), leftovers of a damaged one included."""
    lines = text.split("\n")
    drop: set[int] = set()
    start: int | None = None
    for i, line in enumerate(lines):
        k = _key(line)
        if k == START:
            start = i   # a start inside an unclosed one: what lies between them may be the user's
        elif k == END and start is not None:
            drop.update(range(start, i + 1))
            start = None
    rest = [i for i in range(len(lines)) if i not in drop]
    ours = {i for i in rest if _key(lines[i]) in (START, END, _HEADING) or lines[i].startswith(_PREAMBLE)}
    if ours:   # a damaged block: its entry lines go too, or a superseded rule would stay there as binding
        drop |= ours | {i for i in rest if _ENTRY.match(lines[i]) or _COUNT.match(lines[i])}
    if not drop:
        return text
    out: list[str] = []
    for i, line in enumerate(lines):
        if i in drop:
            continue
        if i - 1 in drop and not _key(line) and out and not _key(out[-1]):
            continue   # the blank line that set the removed block apart
        out.append(line)
    return "\n".join(out)


def render_block(pinned: str, lines_left: int, bytes_left: int) -> list[str]:
    """The block's lines within the room given, or [] when not one entry fits. ``pinned`` is in rank order, user
    constraints and process steps first."""
    body = [ln.replace("<!--", "<! --").replace("-->", "-- >") for ln in pinned.splitlines()]
    first = next((i for i, ln in enumerate(body) if _ENTRY.match(ln)), None)
    if first is None:
        return []
    head, entries = body[:first], [ln for ln in body if _ENTRY.match(ln)]
    capped = next((int(m.group(1)) for ln in body if (m := re.match(r"^(\d+) not shown \(pin cap\)", ln))), 0)

    def tail(n: int) -> list[str]:
        return ["", f"{n} more recorded, not shown here; run `/ledger list` to see all."] if n else []

    fixed = [START, *head, *tail(9999), END]
    room = min(MAX_BLOCK_LINES, lines_left) - len(fixed)
    size = bytes_left - sum(len(ln.encode("utf-8")) + 2 for ln in fixed)
    shown: list[str] = []
    for ln in entries:
        cost = len(ln.encode("utf-8")) + 2   # CRLF at worst
        if len(shown) < room and cost <= size:
            shown.append(ln)
            size -= cost
    if not shown:
        return []
    return [START, *head, *shown, *tail(len(entries) - len(shown) + capped), END]


def update(text: str, pinned: str | None) -> str:
    """MEMORY.md with its block brought up to date, at the end of the file. ``pinned=None`` only removes it."""
    nl = "\r\n" if "\r\n" in text else "\n"
    rest = strip_block(text)
    block: list[str] = []
    if pinned is not None:
        used = len(rest.rstrip().split("\n")) + 1 if rest.strip() else 0
        block = render_block(pinned, MAX_FILE_LINES - used, MAX_FILE_BYTES - len(rest.encode("utf-8")) - 4)
    if not block:
        return rest
    lead = rest.rstrip() + nl * 2 if rest.strip() else ""
    return lead + nl.join(block) + nl
