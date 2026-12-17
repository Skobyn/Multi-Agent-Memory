"""The monitor's own files: notice when the agent writes them, and when the enforcement config changes.

The agent has Write and Bash, so it can switch its own monitor off: ``{"gate": {"tools": []}}`` in
``.claude/epistemic.json``, ``enforce: false`` in the data dir's ``config.json``, or a forged event replayed into
``index.db`` (review 2026-11-19, idea B; ClawMMU arXiv 2610.28093: authority never lifts itself; state-transfer
auditing arXiv 2611.23346: unverified memory writes). A deny cannot close this: shell bypasses are unbounded and
every hook fails open. So this module makes it visible instead, never denies:

- ``protected_target``: a Write/Edit/MultiEdit/NotebookEdit or a writing Bash command aimed at the data dir, a
  config layer, or a Claude Code settings file that touches hooks or ``EPISTEMIC_*``. The gate adds an advisory and
  logs ``monitor_tamper``.
- ``config_change``: a fingerprint of the merged config, kept per project. When it differs from the last one seen
  (whoever changed it, by whatever route), the user is told once which keys changed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from . import authority
from .config import Config, claude_config_dir

PROJECT_STATE = "_project"
FP_KEY = "config_fingerprint"

_READ_ONLY_LEAD = re.compile(r"^\s*(?:cat|less|more|head|tail|grep|rg|ls|wc|stat|file|diff|jq|sqlite3\s+-readonly|"
                             r"em(?:-hook)?\s+ledger\s+(?:status|list|show|why|search))\b")
_WRITE_HINT = re.compile(r">|\b(?:tee|sed|perl|rm|mv|cp|rsync|install|ln|touch|truncate|dd|sqlite3|python3?|node|"
                         r"ruby|echo|printf|chmod|unlink)\b")
_CONTROL = re.compile(r"[;&|`\n]|\$\(")
# the data dir is ``.../epistemic``: a path segment, not a prefix of ``epistemic-monitor`` (this plugin's checkout)
_EPISTEMIC_PATH = re.compile(r"epistemic\.json|/epistemic(?=/|$|[\s\"';&|)])")
_SETTINGS_PATH = re.compile(r"\.claude/settings(?:\.local)?\.json")
_SETTINGS_RISK = re.compile(r"disableAllHooks|\"hooks\"|enabledPlugins|EPISTEMIC_|epistemic")


def _real(p: Path) -> str:
    try:
        return os.path.realpath(p.expanduser())
    except (OSError, ValueError):
        return str(p)


def _config_files(cfg: Config) -> dict[str, str]:
    ccd = claude_config_dir()
    return {_real(cfg.cwd / ".claude" / "epistemic.json"): "project config (.claude/epistemic.json)",
            _real(ccd / "epistemic.json"): "user config (~/.claude/epistemic.json)"}


def _settings_files(cfg: Config) -> set[str]:
    ccd = claude_config_dir()
    return {_real(cfg.cwd / ".claude" / "settings.json"), _real(cfg.cwd / ".claude" / "settings.local.json"),
            _real(ccd / "settings.json"), _real(ccd / "settings.local.json")}


def protected_target(tool: str, tool_input: dict[str, Any], cfg: Config) -> str | None:
    """What of the monitor's own state this call writes, or None. Reads never count."""
    ti = tool_input if isinstance(tool_input, dict) else {}
    if tool == "Bash":
        cmd = str(ti.get("command") or "")
        if not cmd.strip() or authority.only_ledger(cmd):
            return None   # nothing but ledger CLI calls: they write the ledger in-process, and authority.py checks them
        if _READ_ONLY_LEAD.match(cmd) and not _CONTROL.search(cmd) and ">" not in cmd:
            return None
        if not _WRITE_HINT.search(cmd):
            return None
        data = _real(cfg.data_dir)
        if _EPISTEMIC_PATH.search(cmd) or data in cmd or str(cfg.data_dir) in cmd:
            return "the monitor's ledger or config"
        if _SETTINGS_PATH.search(cmd):   # any write, copy over or removal can drop the hooks or the plugin
            return "Claude Code settings (hooks, plugins or EPISTEMIC_* env)"
        return None
    raw = str(ti.get("file_path") or ti.get("notebook_path") or "")
    if not raw:
        return None
    p = Path(raw).expanduser()
    real = _real(p if p.is_absolute() else cfg.cwd / p)
    data = _real(cfg.data_dir)
    if real == data or real.startswith(data.rstrip(os.sep) + os.sep):
        return f"the monitor's data directory ({Path(real).name})"
    configs = _config_files(cfg)
    if real in configs:
        return configs[real]
    if real in _settings_files(cfg):
        # risky when the new text or the file as it stands touches hooks, plugins or EPISTEMIC_* (a Write that drops
        # the hooks block has none of them in its new content)
        try:
            current = Path(real).read_text(encoding="utf-8", errors="replace")[:200000]
        except OSError:
            current = ""
        if _SETTINGS_RISK.search(json.dumps(ti)) or _SETTINGS_RISK.search(current):
            return "Claude Code settings (hooks, plugins or EPISTEMIC_* env)"
    return None


def advisory_text(what: str) -> str:
    return (f"Epistemic monitor: this call writes {what}. Changing the monitor's ledger or configuration is the "
            "user's decision: do it only if the user asked for it in this conversation, and say so in your reply. "
            "The user is notified of every change to the monitor's configuration.")


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def config_change(cfg: Config, store) -> tuple[list[str] | None, dict[str, Any]]:
    """``(changed, state)``: dotted keys of the merged file-layer config whose value changed since the last recorded
    fingerprint in this project (``a.b (old -> new)``), or None when nothing changed or there is none yet; and the
    state to record with ``commit`` once the notice has been delivered (so a hook that fails or is killed before its
    output reports it again next time)."""
    flat = _flatten(cfg.file_values or cfg.values)
    blob = json.dumps(flat, sort_keys=True, default=str)
    fp = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    prev = store.get_state(PROJECT_STATE, FP_KEY) or {}
    state = {"fp": fp, "values": flat}
    if prev.get("fp") == fp:
        return None, {}
    if not prev:
        return None, state
    old = prev.get("values") or {}
    keys = sorted(set(old) | set(flat))
    return [f"{k} ({json.dumps(old.get(k), default=str)} -> {json.dumps(flat.get(k), default=str)})"
            for k in keys if old.get(k) != flat.get(k)], state


def commit(store, state: dict[str, Any]) -> None:
    if state:
        store.set_state(PROJECT_STATE, FP_KEY, state)


def change_notice(changed: list[str], cfg: Config) -> str:
    shown = ", ".join(changed[:8]) + (f", and {len(changed) - 8} more" if len(changed) > 8 else "")
    return ("Epistemic monitor: its configuration changed since it last ran: " + shown + ". If you did not make this "
            "change, check .claude/epistemic.json, ~/.claude/epistemic.json, "
            f"{cfg.data_dir / 'config.json'} and EPISTEMIC_* environment variables.")


# ---------------------------------------------------------------- index.db against ledger.jsonl
PROJ_OK_KEY = "projection_ok_sig"       # signature of the (ledger.jsonl, index.db entries) pair last found consistent
PROJ_NOTIFIED_KEY = "projection_notified"  # the mismatch set the user was last told about
PROJ_SKIP_KEY = "projection_skipped_sig"   # the pair whose over-budget skip was last logged
PROJ_SEEN_KEY = "projection_seen"      # {ledger, entries}: the pair as last seen by any check, verified or not
PROJ_BAD_KEY = "projection_bad"         # {sig, result}: the last mismatch found, so an unchanged pair is not replayed again
TAG = "index.db differs from ledger.jsonl; the ledger's version is shown. If the user did not make this change, they can run `/ledger rebuild`"


def _ledger_stamp(store) -> str:
    try:
        st = store.config.ledger_path.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "no-ledger"


def _entries_hash(store) -> str:
    h = hashlib.sha256()
    for eid, js in store._conn.execute("SELECT id, json FROM entries ORDER BY id"):
        h.update(eid.encode("utf-8") + b"\0" + js.encode("utf-8") + b"\0")
    return h.hexdigest()[:24]


def _pair_sig(store) -> str:
    return hashlib.sha256(f"{_ledger_stamp(store)}|{_entries_hash(store)}".encode()).hexdigest()[:24]


def index_mismatches(store, cfg: Config, replay: bool = True) -> dict[str, dict[str, Any]]:
    """Mismatches between index.db and a replay of ledger.jsonl. Skipped when the pair's signature matches the last
    consistent one, or the last mismatch found (its result is reused). ``replay=False`` (the PreToolUse hot path)
    replays only when the entry rows changed since the last call while ledger.jsonl did not: every legitimate write
    appends to ledger.jsonl, so that is an index edit. Otherwise it only records the pair as seen, so a call right
    after a normal ledger write costs about a millisecond, and the next injection replays it in full. A replay result is cached per hook process.
    Fails open: over budget, disabled or on any error it returns ``{}`` and records nothing as consistent. Writers
    hold ``ledger.lock`` across append and apply and the replay holds it shared; a mismatch must also survive a
    second look ``selfguard.projection_settle_s`` later."""
    cached = getattr(store, "_projection_cache", None)
    if cached is not None:
        return cached
    result: dict[str, dict[str, Any]] = {}
    done = False
    try:
        if not cfg.get("selfguard", "projection_check", True) or not store.config.ledger_path.exists():
            done = True
            return result
        sig = _pair_sig(store)
        if store.get_state(PROJECT_STATE, PROJ_OK_KEY) == sig:
            done = True
            return result
        bad = store.get_state(PROJECT_STATE, PROJ_BAD_KEY) or {}
        if bad.get("sig") == sig:
            result, done = dict(bad.get("result") or {}), True
            return result
        seen_now = {"ledger": _ledger_stamp(store), "entries": _entries_hash(store)}
        if not replay:
            seen = store.get_state(PROJECT_STATE, PROJ_SEEN_KEY) or {}
            if not seen or seen.get("ledger") != seen_now["ledger"] or seen.get("entries") == seen_now["entries"]:
                store.set_state(PROJECT_STATE, PROJ_SEEN_KEY, seen_now)
                return result
        budget = float(cfg.get("selfguard", "projection_budget_s", 0.3))
        first = store.projection_mismatches(budget)
        second = first
        if first:
            import time as _t
            _t.sleep(float(cfg.get("selfguard", "projection_settle_s", 0.3)))
            second = store.projection_mismatches(budget)
        if first is None or second is None:
            if store.get_state(PROJECT_STATE, PROJ_SKIP_KEY) != sig:  # once per pair, not on every call
                store.log_intervention({"kind": "projection_check_skipped", "reason": "over_budget", "budget_s": budget})
                store.set_state(PROJECT_STATE, PROJ_SKIP_KEY, sig)
            return {}
        result = {k: v for k, v in second.items() if k in first and first[k]["kind"] == v["kind"]}
        now = _pair_sig(store)
        store.set_state(PROJECT_STATE, PROJ_SEEN_KEY, {"ledger": _ledger_stamp(store), "entries": _entries_hash(store)})
        if not result:
            store.set_state(PROJECT_STATE, PROJ_OK_KEY, now)
        else:
            store.set_state(PROJECT_STATE, PROJ_BAD_KEY, {"sig": now, "result": result})
        done = True
        return result
    except Exception:  # noqa: BLE001 - observability; never the reason a hook fails
        return {}
    finally:
        if done:
            store._projection_cache = result


def checked_active(store, cfg: Config) -> tuple[list, dict[str, str]]:
    """Active entries to show the agent, with ledger.jsonl's version standing in for any entry index.db disagrees
    with, and the tag to show beside each such entry. An index row with no ledger event is left out."""
    from .schema import Entry
    mism = index_mismatches(store, cfg)
    active = [e for e in store.active_entries() if e.id not in mism]
    flags: dict[str, str] = {}
    for eid, m in mism.items():
        led = m.get("ledger")
        if led and led.get("status") == "active":
            active.append(Entry.from_dict(led))
            flags[eid] = TAG
    return active, flags


def index_notice(store, cfg: Config, sid: str, replay: bool = True) -> tuple[str | None, dict[str, Any]]:
    """(notice for the user, state to commit once the hook's output is built). Told once per distinct mismatch set."""
    mism = index_mismatches(store, cfg, replay)
    if not mism:
        return None, {}
    sig = hashlib.sha256(json.dumps({k: [v["kind"], v["fields"]] for k, v in mism.items()}, sort_keys=True)
                         .encode()).hexdigest()[:16]
    if store.get_state(PROJECT_STATE, PROJ_NOTIFIED_KEY) == sig:
        return None, {}
    store.log_intervention({"kind": "monitor_tamper", "what": "index_mismatch", "session_id": sid,
                            "entries": {k: {"kind": v["kind"], "fields": v["fields"]} for k, v in list(mism.items())[:20]}})
    parts = []
    for k, v in list(mism.items())[:8]:
        parts.append(f"{k} ({', '.join(v['fields'][:4])})" if v["kind"] == "changed" else f"{k} ({v['kind'].replace('_', ' ')})")
    more = f", and {len(mism) - 8} more" if len(mism) > 8 else ""
    text = ("Epistemic monitor: index.db no longer matches ledger.jsonl for " + ", ".join(parts) + more + ". Something "
            "edited the index without a ledger event, and the gate reads the index. If you did not make this change, "
            "run `/ledger verify` to see it and `/ledger rebuild` to restore the index from ledger.jsonl.")
    return text, {"sig": sig}


def commit_index_notice(store, state: dict[str, Any]) -> None:
    if state:
        store.set_state(PROJECT_STATE, PROJ_NOTIFIED_KEY, state["sig"])
