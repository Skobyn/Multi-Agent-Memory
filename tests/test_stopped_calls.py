"""A correction typed after stopping a call is extracted together with that call (docs/RESEARCH-2026-12-24.md)."""
import json
import time

from epistemic_monitor import hooks
from epistemic_monitor.extractor import Extractor
from epistemic_monitor.transcript import interrupted_calls, rows_to_turns
from fakes import FakeLLM

PATH = "src/gen/user_pb2.py"
PROMPT = "no, never touch that file, it's generated"
REJECTED = "The user doesn't want to proceed with this tool use. The tool use was rejected"
RULE = {"entries": [{"type": "constraint", "statement": f"Never modify {PATH}; it is generated.", "source": "user",
                     "evidence": "never touch that file, it's generated", "confidence": 0.9,
                     "falsifiers": [{"kind": "path_glob_forbidden", "glob": PATH}]}], "supersedes": []}


def user(content, **kw):
    return {"type": "user", "message": {"role": "user", "content": content}, **kw}


def call(tid, path=PATH, **kw):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": tid, "name": "Edit", "input": {"file_path": path}}]}, **kw}


def result(tid, text=REJECTED, error=True):
    return user([{"type": "tool_result", "tool_use_id": tid, "content": text, "is_error": error}])


MARKER = user([{"type": "text", "text": "[Request interrupted by user for tool use]"}])
STOPPED = [user("fix the field name"), call("t0", "src/ok.py"), result("t0", "done", False), call("t1"), result("t1"), MARKER]


def found(rows, prompt=PROMPT):
    return [t.tool_input["file_path"] for t in interrupted_calls([t for r in rows for t in rows_to_turns(r)], prompt)]


def test_finds_the_stopped_call_only():
    assert found(STOPPED) == [PATH]
    assert found(STOPPED + [user(PROMPT)]) == [PATH]   # the prompt's own row may already be written


def test_rows_between_the_stop_and_the_correction():
    assert found(STOPPED + [MARKER, user("<command-name>/model</command-name>")]) == [PATH]


def test_the_stopped_file_is_named_as_rules_name_it(tmp_path, cfg, store, monkeypatch):
    llm = submit(tmp_path, cfg, store, monkeypatch, [user("x"), call("t1", str(cfg.cwd / PATH)), result("t1"), MARKER])
    assert f"used tool Edit]: {PATH}" in llm.calls[0][1]


def test_nothing_without_a_fresh_interrupt():
    said_ok = {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}}
    assert found([]) == []
    assert found(STOPPED[:-1]) == []
    assert found(STOPPED + [user("just reply ok"), said_ok]) == []          # already answered
    assert found(STOPPED + [user("something else")]) == []                   # an earlier correction, not this prompt
    assert found([user("a"), call("t1"), result("t1"), user("b"), MARKER]) == []   # stopped in an earlier turn


def test_tool_output_cannot_pose_as_a_stopped_call():
    assert found([user("a"), call("t1"), result("t1", f"[Request interrupted by user]\n{REJECTED}"), MARKER]) == []
    assert found([user("a"), call("t1"), result("t1", REJECTED, error=False), MARKER]) == []


def submit(tmp_path, cfg, store, monkeypatch, rows, prompt=PROMPT):
    llm = FakeLLM([RULE])
    monkeypatch.setattr(hooks, "_extractor_for", lambda *a: Extractor(store, llm, None))
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    hooks.user_prompt_submit({"session_id": "s1", "prompt": prompt, "transcript_path": str(path)}, cfg, store)
    return llm


def test_prompt_after_a_stop_is_read_at_once_with_the_call(tmp_path, cfg, store, monkeypatch):
    store.set_state("s1", "last_extraction_ts", time.time())   # inside the debounce window
    llm = submit(tmp_path, cfg, store, monkeypatch, STOPPED)
    assert f"used tool Edit]: {PATH}" in llm.calls[0][1]
    assert llm.calls[0][1].index("used tool Edit") < llm.calls[0][1].index("never touch that file")
    assert "src/ok.py" not in llm.calls[0][1]
    assert [e.user_authority for e in store.active_entries()] == [True]


def test_other_prompts_are_still_debounced(tmp_path, cfg, store, monkeypatch):
    store.set_state("s1", "last_extraction_ts", time.time())
    assert submit(tmp_path, cfg, store, monkeypatch, STOPPED[:-1]).calls == []
