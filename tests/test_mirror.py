"""The ledger block in MEMORY.md never costs the user a note (docs/RESEARCH-2027-01-01.md, idea B)."""
import os

import pytest

from epistemic_monitor import hooks
from epistemic_monitor.mirror import END, MAX_FILE_BYTES, MAX_FILE_LINES, START, strip_block
from helpers import make_entry

NOTES = ("NOTE-A", "NOTE-B", "NOTE-C")


@pytest.fixture
def md(cfg):
    p = cfg.memory_md_path
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _write(cfg, store, md, text, rounds=3):
    md.write_bytes(text.encode("utf-8"))
    for i in range(rounds):
        make_entry(store, statement=f"Use library number {i} for parsing.")
        hooks.write_pinned(cfg, store)
    return md.read_bytes().decode("utf-8")


DAMAGED = {
    "intact": f"NOTE-A\n{START}\nold\n{END}\nNOTE-B\nNOTE-C\n",
    "end lost": f"NOTE-A\n{START}\nNOTE-B\nNOTE-C\n",
    "start lost": f"NOTE-A\n{END}\nNOTE-B\nNOTE-C\n",
    "reversed": f"NOTE-A\n{END}\nNOTE-B\n{START}\nNOTE-C\n",
    "start start end": f"NOTE-A\n{START}\nNOTE-B\n{START}\nold\n{END}\nNOTE-C\n",
    "two blocks": f"NOTE-A\n{START}\nx\n{END}\nNOTE-B\n{START}\ny\n{END}\nNOTE-C\n",
    "marker quoted in a note": f"NOTE-A the plugin writes {START} here\nNOTE-B\nNOTE-C\n",
    "no block": "NOTE-A\nNOTE-B\nNOTE-C\n",
    "no final newline": "NOTE-A\nNOTE-B\nNOTE-C",
}


@pytest.mark.parametrize("text", DAMAGED.values(), ids=DAMAGED.keys())
def test_every_note_survives_and_one_block_remains(cfg, store, md, text):
    out = _write(cfg, store, md, text)
    assert all(n in out for n in NOTES)
    lines = out.split("\n")
    assert lines.count(START) == lines.count(END) == 1
    assert "Use library number 2" in out


def test_superseded_rule_goes_even_when_both_markers_were_lost(cfg, store, md):
    md.write_text("NOTE-A\n")
    e = make_entry(store, statement="Use PostgreSQL as the primary database.")
    hooks.write_pinned(cfg, store)
    # Claude rewrites the index from what it was shown: comments are stripped before the file is loaded
    md.write_text(md.read_text().replace(START + "\n", "").replace(END + "\n", "") + "NOTE-B\n")
    store.supersede(e.id, None, "moved", by="user")
    make_entry(store, statement="Use MongoDB as the primary database.")
    hooks.write_pinned(cfg, store)
    out = md.read_text()
    assert "PostgreSQL" not in out and out.count("MongoDB") == 1
    assert "NOTE-A" in out and "NOTE-B" in out


def test_a_users_own_copy_of_an_entry_line_is_kept():
    text = "NOTE-A\n- **D-0001** [decision, user]: Use PostgreSQL.\n"
    assert strip_block(text) == text


def test_marker_inside_a_statement_cannot_split_the_block(cfg, store, md):
    md.write_text("NOTE-A\n")
    make_entry(store, type="constraint", statement=f"Never write {END} by hand.")
    sizes = set()
    for i in range(4):
        hooks.write_pinned(cfg, store)
        sizes.add(len(md.read_text()))
    assert len(sizes) == 1 and md.read_text().count(END) == 1


def test_crlf_is_kept(cfg, store, md):
    out = _write(cfg, store, md, "NOTE-A\r\nNOTE-B\r\nNOTE-C\r\n")
    assert out.startswith("NOTE-A\r\nNOTE-B\r\nNOTE-C\r\n")
    assert "\n" not in out.replace("\r\n", "")


def test_unreadable_file_is_left_alone_and_the_audit_is_still_logged(cfg, store, md):
    cfg.values["decision_model"]["provider"] = "none"
    raw = b"NOTE-A \xff\xfe\n"
    md.write_bytes(raw)
    make_entry(store)
    hooks.post_compact({"session_id": "s1", "compact_summary": "nothing"}, cfg, store)
    kinds = [r["kind"] for r in store.recent_interventions(20)]
    assert md.read_bytes() == raw and "mirror_skipped" in kinds and "compaction_audit" in kinds


@pytest.mark.parametrize("n", [0, 100, 130])
def test_file_stays_under_the_limit_and_counts_what_it_left_out(cfg, store, md, n):
    md.write_text("".join(f"- [Topic {i}](t{i}.md): hook\n" for i in range(n)))
    for i in range(40):
        make_entry(store, type="constraint", statement=f"Never touch module number {i}.")
    hooks.write_pinned(cfg, store)
    out = md.read_text()
    shown = out.count("Never touch module")
    assert len(out.splitlines()) <= MAX_FILE_LINES and len(out.encode()) <= MAX_FILE_BYTES
    assert out.count("- [Topic") == n and 0 < shown < 40
    assert f"{40 - shown} more recorded, not shown here" in out


def test_no_room_means_no_block_and_an_old_one_is_removed(cfg, store, md):
    notes = "".join(f"- note {i}\n" for i in range(170))
    make_entry(store)
    md.write_text(notes + f"\n{START}\n- **D-0001** [decision, user]: old rule\n{END}\n")
    hooks.write_pinned(cfg, store)
    assert START not in md.read_text() and "old rule" not in md.read_text()
    assert md.read_text().count("- note") == 170


def test_an_oversized_rule_does_not_hide_the_others(cfg, store, md):
    md.write_text("NOTE-A\n")
    make_entry(store, type="constraint", statement="Never " + "x" * 30_000)
    make_entry(store, type="constraint", statement="Never push to main.")
    hooks.write_pinned(cfg, store)
    assert "Never push to main." in md.read_text() and "1 more recorded" in md.read_text()


def test_switching_it_off_removes_the_block(cfg, store, md):
    assert START in _write(cfg, store, md, "NOTE-A\n")
    cfg.values["pinning"]["mirror_memory_md"] = False
    hooks.write_pinned(cfg, store)
    assert md.read_text().strip() == "NOTE-A"


def test_second_write_changes_nothing(cfg, store, md):
    _write(cfg, store, md, DAMAGED["reversed"])
    before = os.stat(md).st_ino, md.read_bytes()
    hooks.write_pinned(cfg, store)
    assert (os.stat(md).st_ino, md.read_bytes()) == before


def test_no_entries_means_no_block(cfg, store, md):
    md.write_text("NOTE-A\n")
    hooks.write_pinned(cfg, store)
    assert md.read_text() == "NOTE-A\n"


@pytest.mark.parametrize("text", [
    f"NOTE-A\n{START}\n- **D-0001** [decision, user]: Use X.\nNOTE-B\n{END}\nNOTE-C\n",   # added above a marker it cannot see
    f"NOTE-A\n```\n{START}\n- **D-0001** [decision, user]: NOTE-B\n{END}\n```\nNOTE-C\n",
    f"NOTE-A\n~~~md\n## Active decisions (epistemic monitor)\n- **D-0001** [decision, user]: NOTE-B\n~~~\nNOTE-C\n",
], ids=["note inside the block", "fenced block", "fenced heading"])
def test_notes_in_or_quoting_a_block_survive(cfg, store, md, text):
    out = _write(cfg, store, md, text)
    assert all(n in out for n in NOTES) and out.count("Use library number 2") == 1
    assert "Use X." not in out


def test_a_fence_around_the_block_does_not_make_it_permanent(cfg, store, md):
    md.write_text("```\nNOTE-A, a fence the user never closed\n")
    e = make_entry(store, statement="Use PostgreSQL.")
    hooks.write_pinned(cfg, store)
    md.write_text(md.read_text() + "\n```\nNOTE-B\n```\n")
    store.supersede(e.id, None, "moved", by="user")
    hooks.write_pinned(cfg, store)
    assert "PostgreSQL" not in md.read_text() and "NOTE-A" in md.read_text() and "NOTE-B" in md.read_text()
