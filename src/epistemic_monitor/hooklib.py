"""Shared plumbing for hook entry points: stdin JSON in, stdout JSON out,
never crash the session, always leave a log line."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback
from typing import Any, Callable

from .config import Config, load_config
from .store import LedgerStore
from .throttle import is_child

HOOK_EVENT_NAMES = {
    "session_start": "SessionStart",
    "session_end": "SessionEnd",
    "user_prompt_submit": "UserPromptSubmit",
    "pre_tool_use": "PreToolUse",
    "post_tool_use": "PostToolUse",
    "post_tool_use_agent": "PostToolUse",
    "post_tool_batch": "PostToolBatch",
    "stop": "Stop",
    "pre_compact": "PreCompact",
    "post_compact": "PostCompact",
    "subagent_start": "SubagentStart",
    "subagent_stop": "SubagentStop",
}

Handler = Callable[[dict[str, Any], Config, LedgerStore], dict[str, Any] | None]


def read_payload(stream=None) -> dict[str, Any]:
    stream = stream or sys.stdin
    try:
        raw = stream.read()
    except Exception:
        return {}
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def additional_context(event: str, text: str) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": HOOK_EVENT_NAMES[event], "additionalContext": text[:10000]}}


def deny(event: str, reason: str) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": HOOK_EVENT_NAMES[event],
                                   "permissionDecision": "deny", "permissionDecisionReason": reason[:10000]}}


def block(reason: str) -> dict[str, Any]:
    return {"decision": "block", "reason": reason[:10000]}


# What the running hook is, so a kill at the timeout still leaves a record (docs/RESEARCH-2026-11-17.md I2):
# a PreToolUse killed at 25 s used to fail open with no trace at all.
_CURRENT: dict[str, Any] = {}


def _log_killed(signum: int) -> None:
    store = _CURRENT.get("store")
    if store is None:
        return
    store.log_intervention({
        "kind": "hook", "event": _CURRENT.get("event"), "session_id": _CURRENT.get("session_id", ""),
        "tool_use_id": _CURRENT.get("tool_use_id"), "ok": False, "killed": True,
        "duration_ms": int((time.monotonic() - _CURRENT.get("t0", time.monotonic())) * 1000),
        "error": f"killed by signal {signum} (hook timeout?)", "emitted": [],
    })


def _install_term_handler() -> None:
    """When Claude Code kills a hook at its timeout, take the hook's own children (a `claude -p` call) with it
    instead of leaving them to launchd, and log the kill."""
    def _on_term(signum, frame):  # noqa: ANN001
        try:
            # once: a second signal must not re-enter and log twice; log before the slower child kill
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            try:
                _log_killed(signum)
            finally:
                from .llm import kill_children
                kill_children()
        except Exception:  # noqa: BLE001
            pass
        finally:
            os._exit(0)
    try:
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGHUP, _on_term)
    except (ValueError, OSError):
        pass


# hooks whose systemMessage reaches the user (async hooks' output is discarded)
_NOTICE_EVENTS = ("session_start", "pre_tool_use", "post_tool_batch", "stop")


def _problem_notice(event: str, payload: dict[str, Any], cfg: Config | None, store: LedgerStore | None,
                    error: str | None) -> str | None:
    """What is wrong with the monitor itself, for the user only: each cause once per session. Everything here fails
    open, so without this a broken ledger or a typo in the config looks exactly like a session with no conflicts."""
    problems: list[str] = []
    if error:
        what = ("this tool call was not checked against your rules" if event == "pre_tool_use"
                else f"its {HOOK_EVENT_NAMES[event]} step did not finish")
        problems.append(f"{what} ({' '.join(error.strip().splitlines()[-1].split())[:200]})")
    problems += list(getattr(cfg, "problems", []) or []) + list(getattr(store, "problems", []) or [])
    fresh = _unseen(problems, cfg, str(payload.get("session_id", "")))
    if cfg is not None:
        try:   # a repair is news once, whichever process made it
            taken = cfg.repair_notice_path.with_name(f"repaired.{os.getpid()}.txt")
            os.replace(cfg.repair_notice_path, taken)
            fresh = taken.read_text(encoding="utf-8", errors="replace").splitlines() + fresh
            taken.unlink()
        except OSError:
            pass
    if not fresh:
        return None
    return ("Epistemic monitor: " + "; ".join(fresh[:6]) + ". Run `/ledger doctor` for details.")[:4000]


def _unseen(problems: list[str], cfg: Config | None, sid: str) -> list[str]:
    """The problems this session has not been told about. Kept in a file, because index.db may be what is broken."""
    problems = list(dict.fromkeys(problems))
    if not problems or cfg is None:
        return problems
    path = cfg.data_dir / "problems_told.json"
    try:
        told = json.loads(path.read_text(encoding="utf-8"))
        told = told if isinstance(told, dict) else {}
    except (OSError, ValueError):
        told = {}
    mine = told.pop(sid, None)
    mine = [str(x) for x in mine] if isinstance(mine, list) else []
    fresh = [p for p in problems if p[:300] not in mine]
    if fresh:
        told[sid] = (mine + [p[:300] for p in fresh])[-50:]
        try:
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(dict(list(told.items())[-50:])), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass   # it will be said again, which beats not at all
    return fresh


def run(event: str, handler: Handler, payload: dict[str, Any] | None = None, stdout=None) -> int:
    """Execute a hook handler with full error containment. Exit code is always 0:
    the monitor must never be the reason a session fails."""
    out_stream = stdout or sys.stdout
    if is_child():
        # A session the plugin itself started (the claude-cli provider, a background worker): never run the
        # loop inside the loop. Read nothing, log nothing, allow everything.
        return 0
    _install_term_handler()
    payload = read_payload() if payload is None else payload
    t0 = time.monotonic()
    cfg: Config | None = None
    store: LedgerStore | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    try:
        cfg = load_config(payload.get("cwd"))
        store = LedgerStore(cfg)
        _CURRENT.update(store=store, event=event, session_id=payload.get("session_id", ""),
                        tool_use_id=payload.get("tool_use_id"), t0=t0)
        output = handler(payload, cfg, store)
        if store.dirty and event != "post_compact":
            # A supersede, retirement or new entry made inside a hook must reach pinned.md and the MEMORY.md
            # mirror now, not at the next compaction: a revoked entry left there is still read as binding
            # (2609.08258). PostCompact writes the block itself, with the audit's dropped set.
            from .hooks import write_pinned
            write_pinned(cfg, store)
    except Exception:  # noqa: BLE001 - containment by design
        error = traceback.format_exc()[-2000:]
    finally:
        ms = int((time.monotonic() - t0) * 1000)
        if store is not None:
            try:
                store.log_intervention({
                    "kind": "hook", "event": event, "session_id": payload.get("session_id", ""),
                    "tool_use_id": payload.get("tool_use_id"), "duration_ms": ms, "ok": error is None, "error": error,
                    "emitted": sorted(output.keys()) if output else [],
                })
            except Exception:  # noqa: BLE001
                pass
            _CURRENT.clear()
            store.close()
        elif error:
            sys.stderr.write(f"epistemic-monitor {event}: {error}\n")
    if event in _NOTICE_EVENTS:
        try:
            note = _problem_notice(event, payload, cfg, store, error)
        except Exception:  # noqa: BLE001 - the notice must not cost the decision above
            note = None
        if note:
            output = dict(output or {})
            output["systemMessage"] = ((str(output["systemMessage"]) + "\n") if output.get("systemMessage") else "") + note
    if output:
        out_stream.write(json.dumps(output))
        out_stream.flush()
    return 0
