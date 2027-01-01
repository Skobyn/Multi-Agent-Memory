"""The ledger block in Claude Code's auto-memory index (``MEMORY.md``).

The file belongs to the user and to Claude, who both edit it; only the block is ours. Claude Code strips HTML
comments before it loads the file, so an agent that rewrites the index from what it was shown drops our markers
without knowing they exist (review 2027-01-01, idea B). Hence:

- a marker counts only as a whole line outside a code fence;
- only lines in the monitor's own rendered format are ever removed, inside the block as well. Other lines stay;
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


def _fenced(lines: list[str]) -> set[int]:
    """Lines inside a closed Markdown code fence that opens with our marker or heading: the user's example, not ours.
    Any other fence does not count, or an unclosed one above the block would hide the block from us for good."""
    out: set[int] = set()
    open_at, mark = None, ""
    for i, line in enumerate(lines):
        m = re.match(r" {0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\r"))
        if open_at is None:
            if m:
                open_at, mark = i, m.group(1)
        elif m and m.group(1).startswith(mark) and not m.group(2).strip():
            first = next((_key(ln) for ln in lines[open_at + 1:i] if _key(ln)), "")
            if first in (START, _HEADING):
                out.update(range(open_at, i + 1))
            open_at = None
    return out


def strip_block(text: str) -> str:
    """``text`` without the monitor's block(s), leftovers of a damaged one included. Inside a block too, only lines in
    the monitor's own format go: Claude does not see the markers and may have added a note there."""
    lines = text.split("\n")
    fenced = _fenced(lines)
    live = [i for i in range(len(lines)) if i not in fenced]

    def frame(i: int) -> bool:
        return _key(lines[i]) in (START, END, _HEADING) or lines[i].startswith(_PREAMBLE)

    def row(i: int) -> bool:
        return bool(_ENTRY.match(lines[i]) or _COUNT.match(lines[i]))

    inside: set[int] = set()
    start: int | None = None
    for i in live:
        k = _key(lines[i])
        if k == START:
            start = i
        elif k == END and start is not None:
            inside.update(j for j in live if start <= j <= i)
            start = None
    damaged = any(frame(i) for i in live if i not in inside)
    # a damaged block: its entry lines go wherever they are, or a superseded rule would stay there as binding
    drop = {i for i in live if frame(i) or (row(i) and (damaged or i in inside))}
    if not drop:
        return text
    out: list[str] = []
    after_drop = False
    for i, line in enumerate(lines):
        if i in drop:
            after_drop = True
        elif after_drop and not _key(line) and (not out or not _key(out[-1])):
            continue   # blank lines that belonged to the block or set it apart
        else:
            after_drop = after_drop and not _key(line)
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
