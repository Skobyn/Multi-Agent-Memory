"""When the gate's models are slow or down (docs/RESEARCH-2026-12-25.md).

``bounded``   runs a model call under a deadline, so a slow one cannot outlive the hook: Claude Code kills a
              PreToolUse hook at 25 s, and a killed hook allows the call, a deterministic deny included.
``unjudged``  the user rules a call was allowed past without any model having judged them, and why.
``notice``    tells the user, not the agent, once per session and cause.

Nothing here changes a decision.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable

GATE_BUDGET_S = 18.0   # all tiers together; leaves room for start-up and the 20 s read-boundary limit in a 25 s hook
NOTICE_KEY = "judge_notice"   # session state: {"told": [causes], "streak": n}
ADVISOR_RESERVE_S = 6.0   # what the embedding call must leave for the decision model and the advisor
NOT_CONFIGURED = "not configured"
_READ_ONLY = re.compile(r"^\s*(?:git\s+(?:status|log|diff|show|blame)|ls|cat|head|tail|grep|rg|wc|pwd|echo)\b(?!.*\s--(?:output|pre))[^;&|<>`$\n]*$")


def bounded(fn: Callable[[], Any], seconds: float) -> Any:
    """``fn()`` in a daemon thread, or ``TimeoutError`` after ``seconds``. The thread is abandoned, not joined."""
    if seconds <= 0:
        raise TimeoutError("no time left for this call")
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller
            box["error"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"timed out after {seconds:.0f}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def cause(error: str) -> str:
    """A short label for a failed model call. Never the response body: it is remote text and may echo a key."""
    s = str(error or "")
    m = re.search(r"^(?:<?HTTP (?:Error )?)(\d{3})\b", s)
    if m:
        return f"HTTP {m.group(1)}"
    if re.search(r"timed? ?out|rate limiter", s, re.I):
        return "timeout"
    if re.search(r"refused|resolve|Name or service|nodename|unreachable|SSL|CERTIFICATE|Tunnel", s, re.I):
        return "unreachable"
    return "error"


def lasting(c: str) -> bool:
    """Causes that will not clear on their own (a bad key, no credit, no route). Not HTTP 400: that is one request the
    model rejected, for example a change too large for it."""
    return c.split(": ")[-1] in (NOT_CONFIGURED, "unreachable", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")


def read_only(command: str) -> bool:
    return bool(_READ_ONLY.match(command or ""))


def unjudged(candidates: list, scores: dict[str, dict[str, Any]], settled: set[str], has_model: bool,
             advisor_failed: dict[str, str]) -> dict[str, str]:
    """{entry id: "component: cause"} for the user-authority candidates not judged on this call. ``settled``: entries
    another tier decided (a conflict, or a usable advisor verdict). ``advisor_failed``: entries that were due an
    advisor review which failed; a low score alone does not settle those."""
    out: dict[str, str] = {}
    for e in candidates:
        if not e.user_authority or e.id in settled:
            continue
        s = scores.get(e.id) or {}
        if isinstance(s.get("p_conflict"), (int, float)):
            if e.id in advisor_failed:
                out[e.id] = "advisor: " + advisor_failed[e.id]
            continue
        out[e.id] = "decision model: " + (NOT_CONFIGURED if not has_model else "timeout" if s.get("timeout")
                                          else cause(s.get("error", "")))
    return out


def notice(store, sid: str, causes: list[str], what: str) -> tuple[str | None, dict[str, Any] | None]:
    """(message for the user or None, state to save once the hook's output is ready). ``causes`` is empty when the
    model answered, which resets the streak. A cause that may be a blip is reported on the second call in a row."""
    prev = store.get_state(sid, NOTICE_KEY) or {}
    told, streak = list(prev.get("told") or []), int(prev.get("streak") or 0)
    if not causes:
        return None, ({"told": told, "streak": 0} if streak else None)
    streak += 1
    new = sorted({c for c in causes if c not in told and (lasting(c) or streak >= 2)})
    state = {"told": told + new, "streak": streak}
    if not new:
        return None, state
    return (f"Epistemic monitor: {what} ({'; '.join(new)}). Rules with an exact pattern or path "
            "work as usual; rules that need judgment may go unchecked until this is fixed. `/ledger doctor` tests the "
            "connections. You will not be told again this session for the same cause."), state


def report(store, sid: str, causes: list[str], what: str) -> str | None:
    """``notice`` plus saving its state. Best effort: a locked store must not cost the hook its decision."""
    try:
        msg, state = notice(store, sid, causes, what)
        if state is not None:
            store.set_state(sid, NOTICE_KEY, state)
        return msg
    except Exception:  # noqa: BLE001
        return None


def stop_advisor(llm: Any) -> None:
    """After a timeout: no retry from the abandoned thread, and no `claude -p` left running."""
    if hasattr(llm, "max_retries"):
        llm.max_retries = 0
    from .llm import kill_children
    kill_children()


def time_left(t0: float, cap: float = GATE_BUDGET_S) -> float:
    return min(cap, GATE_BUDGET_S - (time.monotonic() - t0))
