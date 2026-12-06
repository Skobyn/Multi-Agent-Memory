"""Hook handlers (DESIGN.md §4), Phase 1.

Capture at PreCompact/SessionEnd; extraction incrementally on each user turn,
in full at PreCompact, and in the background after SessionEnd and Stop;
PostCompact anchor + entailment audit writing the pin block; SessionStart
briefing and post-compaction re-injection; behavior watch on the first tool
batches after a compaction; Tier 0 gate in advisory mode; SUPERSEDE lines
under the authority rule. Gate Tiers 1–3 are Phase 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import authority, background, hooklib, selfguard
from .audit import behavior_watch, dropped_by_entailment, entailment_audit, stale_resurrected_candidates
from .config import Config
from .decision_model import make_decision_model
from .embeddings import make_embedder
from .extractor import Extractor
from .calibration import load_calibration
from .gate import EXTRACTION_INFLIGHT, GatePipeline
from .llm import make_llm
from .pinning import render_briefing, render_pinned, render_pinned_ex
from .store import LedgerStore
from .transcript import (KIND_ASSISTANT_TEXT, KIND_USER_TEXT, capture_transcript, looks_injected, own_words, read_turns,
                         rows_to_turns)

_SUPERSEDE_RE = re.compile(r"\bSUPERSEDE\s+([DCPKR]-\d{4,})\s*:\s*([^\n]+)", re.IGNORECASE)


PENDING_PROMPTS = "pending_prompts"   # session state: user prompts no extraction has read yet


# ---------------------------------------------------------------- helpers
def _session(payload: dict[str, Any]) -> str:
    return str(payload.get("session_id", "") or "unknown")


def _apply_supersede_lines(text: str, by: str, store: LedgerStore, session_id: str) -> list[dict[str, Any]]:
    """Apply ``SUPERSEDE <id>: reason`` lines. Only lines in the author's own words count, for every author: a line
    inside a code fence, a ``>`` quote or a harness envelope is quoted material (a PR comment, a pasted chat log, an
    agent showing the syntax) and is ignored and logged as ``supersede_ignored_quoted``, never applied with any
    authority."""
    applied: list[dict[str, Any]] = []
    raw = text or ""
    own = own_words(raw)
    own_ids = {m.group(1).upper() for m in _SUPERSEDE_RE.finditer(own)}
    for m in _SUPERSEDE_RE.finditer(raw):
        eid = m.group(1).upper()
        if eid not in own_ids:
            store.log_intervention({"kind": "supersede_ignored_quoted", "entry": eid, "by": by, "session_id": session_id})
    for m in _SUPERSEDE_RE.finditer(own):
        ok = store.supersede(m.group(1).upper(), None, m.group(2).strip(), by=by, session_id=session_id)
        applied.append({"entry": m.group(1).upper(), "by": by, "ok": ok})
        store.log_intervention({"kind": "supersede", "entry": m.group(1).upper(), "by": by, "ok": ok,
                                "reason": m.group(2).strip(), "session_id": session_id})
    return applied


def _dm_for(cfg: Config, store: LedgerStore):
    try:
        return make_decision_model(cfg.section("decision_model"), cfg.section("extractor"))
    except Exception as e:  # noqa: BLE001
        store.log_intervention({"kind": "component_unavailable", "component": "decision_model", "error": str(e)[:200]})
        return None


def _extractor_for(cfg: Config, store: LedgerStore, time_budget_s: float) -> Extractor | None:
    try:
        llm = make_llm(cfg.section("extractor"))
    except Exception as e:  # noqa: BLE001
        store.log_intervention({"kind": "component_unavailable", "component": "extractor_llm", "error": str(e)[:200]})
        return None
    try:
        embedder = make_embedder(cfg.section("embeddings"))
    except Exception:  # noqa: BLE001
        embedder = None
    ex = cfg.section("extraction")
    return Extractor(store, llm, embedder, dedup_cosine=float(ex.get("dedup_cosine", 0.92)),
                     max_chars_per_call=int(ex.get("max_chars_per_call", 24000)), max_calls=int(ex.get("max_calls", 6)),
                     time_budget_s=time_budget_s, min_confidence=float(ex.get("min_confidence", 0.5)))


def _advisor_for(cfg: Config, store: LedgerStore):
    try:
        return make_llm(cfg.section("advisor"))
    except Exception as e:  # noqa: BLE001
        store.log_intervention({"kind": "component_unavailable", "component": "advisor_llm", "error": str(e)[:200]})
        return None


def _embedder_for(cfg: Config):
    try:
        return make_embedder(cfg.section("embeddings"))
    except Exception:  # noqa: BLE001
        return None


def _tail_turns(transcript_path: str | None, max_bytes: int = 400_000) -> list:
    """Parse only the tail of the transcript (it may be large and lagging)."""
    if not transcript_path:
        return []
    p = Path(transcript_path)
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            fh.seek(max(0, size - max_bytes))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    turns = []
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        turns.extend(t for t in rows_to_turns(row) if not t.is_sidechain)
    return turns


def _last_human_turn(transcript_path: str | None, max_bytes: int = 400_000) -> tuple[str | None, str]:
    """(text, uuid) of the user's latest own turn (role-typed, harness envelopes and meta rows excluded); text is None
    if unknown."""
    if not transcript_path or not Path(transcript_path).exists():
        return None, ""
    last, uuid = "", ""
    for t in _tail_turns(transcript_path, max_bytes):
        if t.is_human:
            last, uuid = t.text, t.uuid
    return last, uuid


def _last_human_text(transcript_path: str | None, max_bytes: int = 400_000) -> str | None:
    return _last_human_turn(transcript_path, max_bytes)[0]


def _trajectory_slice(transcript_path: str | None, max_turns: int) -> str:
    lines = []
    for t in _tail_turns(transcript_path)[-(max_turns * 3):]:
        if t.kind in (KIND_USER_TEXT, KIND_ASSISTANT_TEXT) and t.text.strip():
            lines.append(f"[{t.role}]: {t.text.strip()[:600]}")
        elif t.kind == "tool_use":
            brief = (t.tool_input or {}).get("file_path") or (t.tool_input or {}).get("command") or ""
            lines.append(f"[tool {t.tool_name}]: {str(brief)[:200]}")
    return "\n".join(lines[-max_turns:])


def _last_assistant_text(transcript_path: str | None, max_bytes: int = 400_000) -> str:
    """Last assistant text in the transcript, reading only the tail (the file may be large and lagging)."""
    if not transcript_path:
        return ""
    p = Path(transcript_path)
    if not p.exists():
        return ""
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            fh.seek(max(0, size - max_bytes))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    last = ""
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        for t in rows_to_turns(row):
            if t.kind == KIND_ASSISTANT_TEXT and not t.is_sidechain and t.text.strip():
                last = t.text
    return last


def _subagent_final_text(transcript_path: str | None, max_bytes: int = 400_000) -> str:
    """A subagent's final report: the `SubagentHandback` message when it used that tool, else its last
    assistant text. Subagent transcripts are all sidechain rows, so the main-transcript readers skip them."""
    if not transcript_path:
        return ""
    p = Path(transcript_path)
    if not p.exists():
        return ""
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            fh.seek(max(0, size - max_bytes))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    last_text, handback = "", ""
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        for t in rows_to_turns(row):
            if t.kind == KIND_ASSISTANT_TEXT and t.text.strip():
                last_text = t.text
            elif t.kind == "tool_use" and t.tool_name == "SubagentHandback":
                inp = t.tool_input or {}
                handback = str(inp.get("message") or inp.get("text") or inp.get("result") or
                               " ".join(str(v) for v in inp.values()))
    return handback or last_text


def _turn_check(cfg: Config, store: LedgerStore, text: str, record: dict[str, Any], who: str = "reply") -> dict[str, Any] | None:
    """Ask the decision model whether `text` contradicts an entry the user made; block with the entry list if so.
    Agent-made entries (premises, the agent's own plans) never block a reply: they go stale, and provenance decides
    force (INTENT principle 6)."""
    active = [e for e in store.active_entries() if e.user_authority]
    if not active:
        record["turn_check_skipped"] = "no user-made entries"
        return None
    dm = _dm_for(cfg, store)
    if dm is None:
        return None
    try:
        from .audit import STOP_CRITERIA, STOP_INSTRUCTIONS
        listed = [{"id": e.id, "type": e.type, "statement": e.statement} for e in active[:25]]
        r = dm.noul(STOP_INSTRUCTIONS, {"entries": listed, "assistant_message": text[-12000:]}, STOP_CRITERIA)
        record["turn_check_p"] = round(r.p_true, 3)
        if r.p_true >= float(cfg.get("gate", "stop_threshold", 0.8)):
            reason = (f"Epistemic monitor: before finishing, reconcile this {who} with the recorded decisions. "
                      "It appears to state or rely on something that contradicts one of them. Either correct it, "
                      "or supersede the entry explicitly with `SUPERSEDE <id>: <reason>`.\n" +
                      "\n".join(f"- {e['id']}: {e['statement']}" for e in listed))
            record["blocked"] = True
            return hooklib.block(reason)
    except Exception as e:  # noqa: BLE001
        record["turn_check_error"] = str(e)[:200]
    return None


def write_status(cfg: Config, session_id: str = "") -> dict[str, Any]:
    """status.json in the data directory: the resolved component roster for the panel and `doctor`.
    No network calls; provider names are resolved the way the factories resolve them."""
    from . import __version__
    from .llm import resolve_provider, to_openrouter_model
    comps: dict[str, Any] = {}
    dm = cfg.section("decision_model")
    comps["decision_model"] = {"provider": dm.get("provider", "typesafe"), "model": dm.get("model", "jev-latest")}
    for role in ("advisor", "extractor"):
        sec = cfg.section(role)
        prov = resolve_provider(str(sec.get("provider", "auto")))
        model = str(sec.get("model", ""))
        comps[role] = {"provider": prov, "model": to_openrouter_model(model) if prov == "openrouter" else model}
    emb = cfg.section("embeddings")
    comps["embeddings"] = {"provider": emb.get("provider", "openrouter"), "model": emb.get("model", "")}
    status = {"version": __version__, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session_id": session_id,
              "components": comps, "gate": {"enforce": bool(cfg.get("gate", "enforce", True)),
                                            "deny_budget": int(cfg.get("gate", "deny_budget", 5))}}
    try:
        cfg.ensure_dirs()
        (cfg.data_dir / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    except OSError:
        pass
    return status


PROJECT_STATE = selfguard.PROJECT_STATE
MIRROR_START, MIRROR_END = "<!-- epistemic-monitor:start -->", "<!-- epistemic-monitor:end -->"
MIRROR_STATE_KEY = "mirror_block_sha"


def mirror_block(text: str) -> str | None:
    """The monitor's block in a MEMORY.md text, markers included, or None."""
    if MIRROR_START not in text:
        return None
    pre, rest = text.split(MIRROR_START, 1)
    if MIRROR_END not in rest:
        return None
    return MIRROR_START + rest.split(MIRROR_END, 1)[0] + MIRROR_END


def _block_sha(block: str) -> str:
    return hashlib.sha256(block.encode("utf-8")).hexdigest()[:32]


def _mirror_memory_md(cfg: Config, pinned: str, max_lines: int = 40, store: LedgerStore | None = None) -> None:
    """Maintain a bounded section in Claude Code's auto-memory index so the ledger
    survives even if hooks are disabled. Never creates MEMORY.md on its own. Records a hash of the block it wrote,
    so that SessionStart can tell an edit by anyone else from a ledger change (review 2026-12-06, idea A)."""
    path = cfg.memory_md_path
    if not path.exists():
        return
    block = "\n".join([MIRROR_START, *pinned.splitlines()[:max_lines], MIRROR_END])
    old = path.read_text(encoding="utf-8")
    if mirror_block(old) is not None:
        pre, rest = old.split(MIRROR_START, 1)
        _, post = rest.split(MIRROR_END, 1)
        text = pre + block + post
    else:
        text = old.rstrip() + "\n\n" + block + "\n"
    _write_if_changed(path, text, old)
    if store is not None:
        try:
            store.set_state(PROJECT_STATE, MIRROR_STATE_KEY, _block_sha(block))
        except Exception:  # noqa: BLE001 - observability only
            pass


def mirror_check(cfg: Config, store: LedgerStore) -> str | None:
    """What happened to the MEMORY.md mirror block since the monitor last wrote it: "edited", "removed" or None.
    Claude Code and the agent edit MEMORY.md freely; only the block between the monitor's markers is checked."""
    if not cfg.get("pinning", "mirror_memory_md", True):
        return None
    want = store.get_state(PROJECT_STATE, MIRROR_STATE_KEY)
    if not want:
        return None
    try:
        text = cfg.memory_md_path.read_text(encoding="utf-8")
    except OSError:
        return None
    block = mirror_block(text)
    if block is None:
        return "removed"
    return "edited" if _block_sha(block) != want else None


def _write_if_changed(path: Path, text: str, old: str | None = None) -> bool:
    """Replace ``path`` atomically, and only when the content differs: these files are refreshed from every hook
    that changes the ledger, and MEMORY.md is also edited by Claude Code itself."""
    if old is None:
        try:
            old = path.read_text(encoding="utf-8")
        except OSError:
            old = None
    if old == text:
        return False
    target = Path(os.path.realpath(path))  # keep a symlinked MEMORY.md a symlink
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        if target.exists():
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return True


_REPINNED_RE = re.compile(r"^- \*\*([A-Z]-\d+)\*\* \[[^\]]*\] \[re-pinned: dropped by compaction\]", re.MULTILINE)


def _repinned_ids(cfg: Config) -> set[str]:
    """Ids the last compaction audit marked as dropped, read back from pinned.md so that a refresh between
    compactions keeps the marks."""
    try:
        return set(_REPINNED_RE.findall(cfg.pinned_path.read_text(encoding="utf-8")))
    except OSError:
        return set()


def write_pinned(cfg: Config, store: LedgerStore, dropped: set[str] | None = None) -> str:
    """Render the pin block from the live ledger. ``dropped`` is the compaction audit's result; ``None`` means a
    refresh between compactions (a hook or CLI command changed the ledger), which keeps the last audit's marks."""
    active = store.active_entries()
    marks = dropped if dropped is not None else _repinned_ids(cfg)
    pinned, omitted = render_pinned_ex(active, marks, cfg.get("pinning", "max_entries", 25),
                                       cfg.get("pinning", "max_chars", 10000))
    if omitted and dropped is not None:  # only on the compaction path, so CLI edits do not spam the log
        store.log_intervention({"kind": "pin_truncated", "omitted": omitted, "active_entries": len(active)})
    _write_if_changed(cfg.pinned_path, pinned)
    store.dirty = False
    if cfg.get("pinning", "mirror_memory_md", True):
        _mirror_memory_md(cfg, pinned, store=store)
    return pinned


# ---------------------------------------------------------------- session lifecycle
def _session_start(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    source = str(payload.get("source", "startup"))
    active = store.active_entries()
    pending = [p for p in pending_dir(cfg).glob("*.json")] if source != "compact" else []
    pid = background.spawn(cfg, ["extract-pending"]) if pending else None
    store.log_intervention({"kind": "session_start", "source": source, "active_entries": len(active),
                            "pending_captures": len(pending), "background_pid": pid, "session_id": _session(payload)})
    write_status(cfg, _session(payload))
    if source == "compact" and cfg.pinned_path.exists():
        return hooklib.additional_context("session_start", cfg.pinned_path.read_text(encoding="utf-8"))
    if not active:
        return None
    if cfg.get("drift", "enabled", False):
        from .drift import drift_check
        drift_check(store, cfg.cwd, cfg.get("drift", "time_budget_s", 0.2), session_id=_session(payload))
        active = store.active_entries()
    orphaned = store.needs_review()
    text = render_briefing(active, orphaned, cfg.get("pinning", "max_entries", 25), cfg.get("pinning", "max_chars", 10000))
    return hooklib.additional_context("session_start", text)


def pending_dir(cfg: Config) -> Path:
    d = cfg.data_dir / "pending"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mark_pending(cfg: Config, capture: Path, session_id: str) -> Path:
    """Record a capture whose extraction has not completed. The background worker
    removes the marker when done; the next SessionStart retries anything left."""
    marker = pending_dir(cfg) / (capture.name + ".json")
    marker.write_text(json.dumps({"capture": str(capture), "session_id": session_id, "created": time.time()}), encoding="utf-8")
    return marker


def session_end(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    # Capture only (DESIGN §11 decision 3); extraction of the tail runs detached, and is
    # retried at the next SessionStart if the detached worker never finishes (a `-p` session
    # or a cloud sandbox can take its network down with it).
    sid = _session(payload)
    path = payload.get("transcript_path")
    out = capture_transcript(path, cfg.transcripts_dir, f"{sid}-end-{int(time.time())}") if path else None
    pid = None
    if out is not None and out.exists() and cfg.get("extraction", "background_on_session_end", True):
        mark_pending(cfg, out, sid)
        pid = background.spawn(cfg, ["extract-pending"])
    store.log_intervention({"kind": "capture", "event": "session_end", "reason": payload.get("reason"),
                            "file": str(out) if out else None, "background_pid": pid, "session_id": sid})
    return None


# ---------------------------------------------------------------- compaction
def pre_compact(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    path = payload.get("transcript_path")
    record: dict[str, Any] = {"kind": "capture", "event": "pre_compact", "trigger": payload.get("trigger"),
                              "custom_instructions": bool(payload.get("custom_instructions")), "session_id": sid}
    if path and Path(path).exists():
        out = capture_transcript(path, cfg.transcripts_dir, f"{sid}-precompact-{int(time.time())}")
        turns, stats = read_turns(path, after_uuid=store.get_watermark(sid))
        record.update(file=str(out), lines=stats.lines, parsed=stats.parsed, errors=stats.errors,
                      new_turns=len(turns), compactions_seen=stats.compactions, versions=sorted(stats.versions))
        ex = _extractor_for(cfg, store, float(cfg.get("extraction", "full_time_budget_s", 40)))
        if ex is not None and turns:
            record["extraction"] = ex.run(turns, sid, mode="full").to_dict()
        if stats.last_uuid:
            store.set_watermark(sid, stats.last_uuid)
    else:
        record["file"] = None
        record["note"] = "transcript_path missing"
    store.set_state(sid, "post_compaction_batches", int(cfg.get("audit", "behavior_watch_batches", 3)))
    store.log_intervention(record)
    return None  # PreCompact cannot inject context; never block compaction.


def post_compact(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    """Anchor audit, entailment audit, and pin block (DESIGN §7 steps 1–3)."""
    sid = _session(payload)
    summary = str(payload.get("compact_summary") or "")
    active = store.active_entries()
    dropped_anchor: set[str] = set()
    no_anchor = 0
    for e in active:
        if not e.anchors:
            no_anchor += 1
            continue
        if not any(a and a in summary for a in e.anchors):
            dropped_anchor.add(e.id)
    scores: dict[str, float | None] = {}
    dropped_ent: set[str] = set()
    if active and summary and cfg.get("audit", "entailment_check", True):
        dm = _dm_for(cfg, store)
        if dm is not None:
            scores = entailment_audit(active, summary, dm, float(cfg.get("audit", "entailment_threshold", 0.5)),
                                      time_budget_s=float(cfg.get("audit", "entailment_time_budget_s", 10)))
            dropped_ent = dropped_by_entailment(scores, float(cfg.get("audit", "entailment_threshold", 0.5)))
    dropped = dropped_anchor | dropped_ent
    audited = {e.id for e in active if e.anchors or scores.get(e.id) is not None}
    pinned = write_pinned(cfg, store, dropped)
    stale = stale_resurrected_candidates(store.entries("superseded"), active, summary,
                                         int(cfg.get("audit", "stale_check_limit", 5)))
    store.log_intervention({
        "kind": "compaction_audit", "stale_resurrected_candidate": stale, "session_id": sid, "trigger": payload.get("trigger"),
        "active": len(active), "audited": len(audited), "dropped": sorted(dropped),
        "dropped_by_anchor": sorted(dropped_anchor), "dropped_by_entailment": sorted(dropped_ent),
        "entailment_scores": {k: (round(v, 3) if v is not None else None) for k, v in scores.items()},
        "unaudited": len(active) - len(audited),
        "retention": (len(audited) - len(dropped & audited)) / len(audited) if audited else None,
        "summary_chars": len(summary), "pinned_chars": len(pinned),
    })
    return None  # PostCompact cannot inject; SessionStart[compact] emits pinned.md.


# ---------------------------------------------------------------- per turn
def _run_failed(res: Any) -> bool:
    """A model error or an exhausted budget; a per-entry validation error ("D-0003: ...") is not a failed run."""
    return res is None or any(not re.match(r"[DCPKR]-\d+:", str(e)) for e in res.errors)


def _requeue(cfg: Config, store: LedgerStore, sid: str, prompts: list[str]) -> None:
    for p in prompts:
        store.append_state(sid, PENDING_PROMPTS, p[-12000:], int(cfg.get("extraction", "pending_prompts_max", 8)))


def user_prompt_submit(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    prompt = str(payload.get("prompt") or "")
    # a harness envelope delivered as a prompt (a background task's result, another agent's message) is not the user
    applied = _apply_supersede_lines(prompt, "agent" if looks_injected(prompt) else "user", store, sid)
    record: dict[str, Any] = {"kind": "prompt", "session_id": sid, "chars": len(prompt), "supersedes": applied}
    if cfg.get("extraction", "incremental", True) and len(prompt.strip()) >= 12:
        last = float(store.get_state(sid, "last_extraction_ts", 0) or 0)
        min_gap = float(cfg.get("extraction", "min_interval_s", 20))
        if time.time() - last < min_gap:
            record["extraction"] = {"skipped": "debounced", "seconds_since_last": round(time.time() - last, 1)}
        else:
            from .throttle import slot
            with slot("extraction", int(cfg.get("extraction", "max_concurrent", 2))) as got:
                if not got:
                    record["extraction"] = {"skipped": "busy", "max_concurrent": int(cfg.get("extraction", "max_concurrent", 2))}
                else:
                    ex = _extractor_for(cfg, store, float(cfg.get("extraction", "incremental_time_budget_s", 20)))
                    if ex is not None:
                        store.set_state(sid, "last_extraction_ts", time.time())
                        prev = _last_assistant_text(payload.get("transcript_path"))
                        earlier = [str(p) for p in store.pop_state(sid, PENDING_PROMPTS)]
                        room = int(cfg.get("extraction", "max_chars_per_call", 24000)) - len(prompt[-12000:]) - len(prev[-6000:])
                        if sum(len(p[-12000:]) for p in earlier) > room:
                            # they would push the current prompt (the one the gate may be waiting for) past the first
                            # chunk; leave them for the Stop worker (review, 2026-11-18)
                            _requeue(cfg, store, sid, earlier)
                            record["earlier_prompts_deferred"] = len(earlier)
                            earlier = []
                        # read boundary (2611.19264): the gate waits for this run before denying on a user entry
                        started = time.time()
                        store.set_state(sid, EXTRACTION_INFLIGHT, started)
                        res = None
                        try:
                            res = ex.run_incremental(prompt, prev, sid, earlier)
                            record["extraction"] = res.to_dict()
                        finally:
                            store.clear_state_if(sid, EXTRACTION_INFLIGHT, started)   # a later run's marker stays
                            if _run_failed(res):
                                # a failed or cut-short run keeps every prompt it was given, the current one included
                                _requeue(cfg, store, sid, earlier + ([prompt] if not looks_injected(prompt) else []))
                                record["requeued"] = True
                        if earlier:
                            record["extraction"]["earlier_prompts"] = len(earlier)
        if "skipped" in (record.get("extraction") or {}) and not looks_injected(prompt):
            # a skipped user prompt used to be read again only at compaction or session end: a rule stated in a quick
            # follow-up went unrecorded, and a revision in it never reached the gate. Keep it for the next run or Stop.
            _requeue(cfg, store, sid, [prompt])
            record["extraction"]["queued"] = True
    store.log_intervention(record)
    return None


def _pre_tool_use(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    tool = str(payload.get("tool_name") or "")
    if tool not in cfg.get("gate", "tools", []):
        return None
    if tool == "Bash" and cfg.get("gate", "authority_check", True):
        ti = payload.get("tool_input")
        command = str(ti.get("command") or "") if isinstance(ti, dict) else ""
        if authority.needs_check(command):
            enforce = bool(cfg.get("gate", "enforce", True))
            try:
                user_text, turn_uuid = _last_human_turn(payload.get("transcript_path"), 4_000_000)
                # the turn's own row id, so the same command typed again in a later turn is a new grant (review of #25)
                turn = turn_uuid or hashlib.sha256((user_text or "").encode("utf-8")).hexdigest()[:16]
                used_state = store.get_state(sid, "authority_used", {}) or {}
                used = {tuple(x) for x in used_state.get("ops", [])} if used_state.get("turn") == turn else set()
                reason, granted = authority.check(command, user_text, used)
            except Exception as e:  # noqa: BLE001 - this check fails closed, unlike the rest of the gate
                reason, granted = f"Epistemic monitor: the ledger authority check failed ({type(e).__name__}); not running it.", []
            if reason:
                if payload.get("agent_id") and enforce:
                    _note_subagent_hit(store, sid, str(payload["agent_id"]), ["user authority"], "deny")
                store.log_intervention({"kind": "authority_check", "session_id": sid, "tool_use_id": payload.get("tool_use_id"),
                                        "agent_id": payload.get("agent_id"), "command": command[:300], "enforce": enforce, "decision": "deny" if enforce else "advisory"})
                return hooklib.deny("pre_tool_use", reason) if enforce else hooklib.additional_context("pre_tool_use", reason)
            if granted:
                store.set_state(sid, "authority_used", {"turn": turn, "ops": sorted([list(x) for x in used | set(granted)])})
                alone = authority.only_ledger(command)
                store.log_intervention({"kind": "authority_check", "session_id": sid, "tool_use_id": payload.get("tool_use_id"),
                                        "command": command[:300], "decision": "granted", "gated": not alone})
                if alone:
                    # the user typed this exact ledger command: a ledger edit is not a project change, so the gate does
                    # not score it against the ledger (an extracted agent rule must not veto the user's own /ledger
                    # confirm). Anything chained to it (`&& rm x`) is not covered by the grant and goes through the gate.
                    return None
    history = list(store.get_state(sid, "tool_history", []) or [])
    entries = store.active_entries()
    dm = _dm_for(cfg, store) if entries else None
    llm = _advisor_for(cfg, store) if entries else None
    embedder = _embedder_for(cfg) if entries else None
    pipeline = GatePipeline(store, cfg, dm=dm, llm=llm, embedder=embedder, calibration=load_calibration(cfg))
    last_advice = str(store.get_state(sid, "last_advice", "") or "")
    slice_text = _trajectory_slice(payload.get("transcript_path"), int(cfg.get("gate", "advisor_slice_turns", 12))) if entries else ""
    result = pipeline.evaluate(tool, payload.get("tool_input") or {}, sid, history, slice_text, last_advice)
    # record this call in the session's tool history (for structural signals and process-order falsifiers)
    ch = result.change
    history.append({"tool": tool, "path": ch.path, "command": ch.command[:300], "fingerprint": ch.fingerprint(),
                    "mutating": ch.is_mutating, "decision": result.decision})
    store.set_state(sid, "tool_history", history[-int(cfg.get("gate", "history_max", 60)):])
    if result.advisor and result.advisor.get("next_step"):
        store.set_state(sid, "last_advice", result.advisor["next_step"])
    output: dict[str, Any] | None = None
    if result.decision == "deny":
        output = hooklib.deny("pre_tool_use", result.reason)
    elif result.decision == "advisory":
        output = hooklib.additional_context("pre_tool_use", result.reason)
    elif result.structural or (result.advisor and result.first_mutating_write and result.advisor.get("next_step")):
        notes = [f"Epistemic monitor note: {x['detail']}" for x in result.structural]
        if result.advisor and result.first_mutating_write and result.advisor.get("verdict") == "consistent":
            notes.append("Epistemic monitor (first edit review): " + result.advisor["next_step"])
        if notes:
            output = hooklib.additional_context("pre_tool_use", "\n".join(notes))
    if payload.get("agent_id") and result.decision in ("deny", "advisory") and result.conflicts:
        _note_subagent_hit(store, sid, str(payload["agent_id"]), result.conflicts, result.decision)
    store.log_intervention({"kind": "gate", "session_id": sid, "tool_use_id": payload.get("tool_use_id"),
                            "agent_id": payload.get("agent_id"),
                            "enforce": bool(cfg.get("gate", "enforce", True)),
                            "shadow_decision": "deny" if result.conflicts else "allow", **result.to_dict()})
    return output


def post_tool_use(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    store.log_intervention({"kind": "post_tool_use", "session_id": _session(payload),
                            "tool": payload.get("tool_name"), "duration_ms": payload.get("duration_ms")})
    return None


SUBAGENT_HITS = "subagent_hits:"   # session state, per agent id: the gate's denies/flags on that subagent's calls


def _note_subagent_hit(store: LedgerStore, sid: str, agent_id: str, ids: list[str], decision: str) -> None:
    store.append_state(sid, SUBAGENT_HITS + agent_id, {"ids": list(ids), "decision": decision}, 200)


def _subagent_hits(store: LedgerStore, sid: str, agent_id: str, advisories: bool) -> dict[str, dict[str, int]]:
    """Entry ids the gate denied (and, optionally, flagged) on this subagent's calls since its last handoff. Kept in
    session state, not read back from the shared log, so a long run or parallel sessions cannot push them out."""
    hits: dict[str, dict[str, int]] = {}
    for r in store.pop_state(sid, SUBAGENT_HITS + agent_id):
        decision = str((r or {}).get("decision"))
        if decision not in (("deny", "advisory") if advisories else ("deny",)):
            continue
        for eid in (r or {}).get("ids") or []:
            hits.setdefault(eid, {}).setdefault(decision, 0)
            hits[eid][decision] += 1
    return hits


def _report_text(resp: Any) -> str:
    """The subagent's own report: the text blocks of ``content`` (not the lead's prompt or other fields)."""
    if isinstance(resp, dict):
        content = resp.get("content")
        if isinstance(content, list):
            return "\n".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
        if isinstance(content, str):
            return content
        return ""
    return str(resp or "")


def post_tool_use_agent(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    """Subagent handoff (arXiv 2611.22245: conflicts a worker hits often never reach the lead). Runs in the lead
    when its Agent/Task call returns. SubagentStop cannot do this: its context goes to the subagent and re-runs it
    (probe 2026-11-18). Lists the entries the gate denied on the subagent's own calls that its report leaves out."""
    if not cfg.get("gate", "subagent_handoff", True):
        return None
    sid = _session(payload)
    resp = payload.get("tool_response")
    aid = resp.get("agentId") if isinstance(resp, dict) else None
    if not aid:
        return None   # a background launch returns before the subagent has run anything
    hits = _subagent_hits(store, sid, str(aid), bool(cfg.get("gate", "subagent_handoff_advisories", False)))
    report = _report_text(resp)
    missing = {eid: d for eid, d in hits.items() if not re.search(r"(?<![\w-])" + re.escape(eid) + r"(?![\w-])", report)}
    store.log_intervention({"kind": "subagent_handoff", "session_id": sid, "agent_id": aid,
                            "agent_type": resp.get("agentType"), "hits": hits, "unreported": sorted(missing)})
    if not missing:
        return None
    by_id = {e.id: e for e in store.entries(None)}
    lines = []
    for eid, d in sorted(missing.items()):
        what = ", ".join(f"{n}x {'denied' if k == 'deny' else 'flagged'}" for k, n in sorted(d.items()))
        e = by_id.get(eid)
        lines.append(f"- {eid} ({what})" + (f": {e.statement[:160]}" if e else " (a ledger command that needs the user)"))
    return hooklib.additional_context(
        "post_tool_use",
        f"Epistemic monitor: the {resp.get('agentType') or 'sub'} agent's tool calls were stopped by these ledger "
        "entries, and its report does not mention them. Check whether it worked around them before relying on its "
        "result:\n" + "\n".join(lines))


def post_tool_batch(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    remaining = int(store.get_state(sid, "post_compaction_batches", 0) or 0)
    calls = payload.get("tool_calls") or []
    record: dict[str, Any] = {"kind": "batch", "session_id": sid, "tool_calls": len(calls),
                              "behavior_watch_remaining": max(0, remaining - 1) if remaining else 0}
    output: dict[str, Any] | None = None
    if remaining > 0:
        store.set_state(sid, "post_compaction_batches", remaining - 1)
        active = store.active_entries()
        if calls and active and cfg.get("audit", "behavior_watch", True):
            dm = _dm_for(cfg, store)
            if dm is not None:
                try:
                    p, ms = behavior_watch(active, calls, dm)
                    record.update(behavior_watch_p=round(p, 3), behavior_watch_ms=ms)
                    if p >= float(cfg.get("audit", "behavior_watch_threshold", 0.6)):
                        pinned = cfg.pinned_path.read_text(encoding="utf-8") if cfg.pinned_path.exists() else write_pinned(cfg, store)
                        output = hooklib.additional_context(
                            "post_tool_batch",
                            "Epistemic monitor: the last tool batch appears to conflict with decisions recorded before "
                            "the context was compacted. Re-read them before continuing:\n\n" + pinned)
                        record["reinjected"] = True
                except Exception as e:  # noqa: BLE001
                    record["behavior_watch_error"] = str(e)[:200]
    store.log_intervention(record)
    return output


def stop(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    last = str(payload.get("last_assistant_message") or "")
    applied = _apply_supersede_lines(last, "agent", store, sid)
    record: dict[str, Any] = {"kind": "stop", "session_id": sid, "stop_hook_active": bool(payload.get("stop_hook_active")),
                              "chars": len(last), "supersedes": applied}
    output: dict[str, Any] | None = None
    if cfg.get("gate", "stop_check", True) and not payload.get("stop_hook_active") and len(last) >= 80 \
            and bool(cfg.get("gate", "enforce", True)):
        output = _turn_check(cfg, store, last, record, "reply")
    if cfg.get("extraction", "on_stop", True) and len(last) >= int(cfg.get("extraction", "stop_min_chars", 200)):
        tmp = cfg.data_dir / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        f = tmp / f"{sid}-stop-{int(time.time() * 1000)}.txt"
        f.write_text(last, encoding="utf-8")
        record["background_pid"] = background.spawn(cfg, ["extract-text", str(f), "--session", sid, "--role", "assistant"])
    if cfg.get("extraction", "incremental", True) and store.get_state(sid, PENDING_PROMPTS):
        # the worker reads the prompts from the store, not from a file the agent could rewrite first
        record["pending_prompts_pid"] = background.spawn(cfg, ["extract-prompts", "--session", sid])
    store.log_intervention(record)
    return output  # at most one block per turn (stop_hook_active guard)


# ---------------------------------------------------------------- subagents
def subagent_start(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    active = store.active_entries()
    text, omitted = render_pinned_ex(active, None, 15, 3000, title="Project decisions you must honor")
    store.log_intervention({"kind": "subagent_start", "session_id": _session(payload), "agent_id": payload.get("agent_id"),
                            "agent_type": payload.get("agent_type"), "active_entries": len(active),
                            "payload_keys": sorted(payload),
                            "omitted": omitted})
    if not active:
        return None
    return hooklib.additional_context("subagent_start", text)


def subagent_stop(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    """Turn check on a subagent's final report (DESIGN §4): block it once, with the entries, when it states or
    relies on something that contradicts the ledger. SUPERSEDE lines in a subagent report carry agent authority."""
    sid = _session(payload)
    path = payload.get("agent_transcript_path") or payload.get("transcript_path")
    text = str(payload.get("last_assistant_message") or "") or _subagent_final_text(path)
    record: dict[str, Any] = {"kind": "subagent_stop", "session_id": sid, "agent_id": payload.get("agent_id"),
                              "agent_type": payload.get("agent_type"), "chars": len(text),
                              "stop_hook_active": bool(payload.get("stop_hook_active")),
                              "payload_keys": sorted(k for k in payload if k != "last_assistant_message")}
    record["supersedes"] = _apply_supersede_lines(text, "agent", store, sid) if text else []
    output: dict[str, Any] | None = None
    if cfg.get("gate", "subagent_check", True) and bool(cfg.get("gate", "enforce", True)) \
            and not payload.get("stop_hook_active") and len(text) >= 80:
        output = _turn_check(cfg, store, text, record, "subagent report")
    store.log_intervention(record)
    return output



# ---------------------------------------------------------------- the monitor's own files (selfguard.py)
def _config_notice(cfg: Config, store: LedgerStore, sid: str) -> tuple[str | None, dict[str, Any]]:
    """(notice for the user, state to commit after the hook's output is built). The user is told once when the
    config file layers changed since the monitor last ran in this project."""
    try:
        changed, state = selfguard.config_change(cfg, store)
    except Exception:  # noqa: BLE001 - observability only
        return None, {}
    if not changed:
        return None, state
    store.log_intervention({"kind": "monitor_tamper", "what": "config_changed", "session_id": sid, "keys": changed[:20]})
    return selfguard.change_notice(changed, cfg), state


def _with_notes(event: str, output: dict[str, Any] | None, agent_note: str | None, user_note: str | None) -> dict[str, Any] | None:
    """Add an agent-facing note (additionalContext, or the deny reason) and a user-facing ``systemMessage``."""
    if not agent_note and not user_note:
        return output
    out = dict(output or {})
    if agent_note:
        hso = dict(out.get("hookSpecificOutput") or {"hookEventName": hooklib.HOOK_EVENT_NAMES[event]})
        field_name = "permissionDecisionReason" if hso.get("permissionDecision") == "deny" else "additionalContext"
        hso[field_name] = ((str(hso.get(field_name) or "") + "\n\n") if hso.get(field_name) else "") + agent_note
        hso[field_name] = hso[field_name][:10000]
        out["hookSpecificOutput"] = hso
    if user_note:
        out["systemMessage"] = ((str(out["systemMessage"]) + "\n") if out.get("systemMessage") else "") + user_note
    return out


def _ledger_notice(cfg: Config, store: LedgerStore, sid: str) -> tuple[str | None, dict[str, Any] | None]:
    """(notice for the user, mark to record once delivered): lines in ledger.jsonl the monitor did not write."""
    try:
        finding, mark = store.ledger_mark_check()
        if not finding:
            return None, mark
        return _ledger_finding_notice(cfg, store, sid, finding), mark
    except Exception:  # noqa: BLE001 - observability only; a forged line must never break SessionStart
        return None, None


def _d(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _ledger_finding_notice(cfg: Config, store: LedgerStore, sid: str, finding: dict[str, Any]) -> str:
    path = cfg.ledger_path
    if finding["kind"] == "rewritten":
        store.log_intervention({"kind": "monitor_tamper", "what": "ledger_rewritten", "session_id": sid,
                                "size": finding.get("size"), "mark": finding.get("mark")})
        return (f"Epistemic monitor: {path} was truncated or edited outside the monitor since its last write. The "
                "active ledger (index.db) is unchanged, but rebuilding it would replay the edited file. If you did not "
                "edit it, check the file against `em-hook ledger list --all`.")
    events = [_d(e) for e in finding.get("events") or []]
    kinds = sorted({str(e.get("event") or "?")[:40] for e in events})
    user = [e for e in events if e.get("by") == "user" or (e.get("event") == "entry_add" and
            _d(_d(e.get("entry")).get("provenance")).get("source") == "user")]
    store.log_intervention({"kind": "monitor_tamper", "what": "ledger_appended", "session_id": sid,
                            "events": len(events), "event_kinds": kinds, "user_authority": len(user)})
    named = ", ".join(sorted({str(e.get("old") or e.get("id") or _d(e.get("entry")).get("id") or "?")[:20] for e in user})[:10])
    return (f"Epistemic monitor: {path} holds {len(events)} line(s) the monitor did not write ({', '.join(kinds)})"
            + (f", {len(user)} of them claiming user authority ({named})" if user else "")
            + ". They are not in the active ledger, but would take effect if index.db is rebuilt. If you did not add "
            "them, remove them from the file.")


def _mirror_notice(cfg: Config, store: LedgerStore, sid: str) -> tuple[str | None, str | None]:
    """(agent note, user note) when the MEMORY.md mirror block was changed by someone else; the block is restored
    from the ledger before the notes go out."""
    try:
        what = mirror_check(cfg, store)
        if not what:
            return None, None
        write_pinned(cfg, store)
        store.log_intervention({"kind": "monitor_tamper", "what": f"mirror_{what}", "session_id": sid,
                                "file": str(cfg.memory_md_path)})
    except Exception:  # noqa: BLE001
        return None, None
    return ("Epistemic monitor: the ledger block in MEMORY.md was " + what + " outside the monitor and has been "
            "restored from the ledger. Where an earlier copy of that block differs from this session's ledger "
            "briefing, the briefing is the record."), (
            f"Epistemic monitor: the ledger mirror block in {cfg.memory_md_path} was {what} since the monitor last "
            "wrote it. It has been restored from the ledger.")


def session_start(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    sid = _session(payload)
    notice, state = _config_notice(cfg, store, sid)
    ledger_note, mark = _ledger_notice(cfg, store, sid)
    mirror_agent, mirror_user = _mirror_notice(cfg, store, sid)
    user_note = "\n".join(n for n in (notice, ledger_note, mirror_user) if n) or None
    out = _session_start(payload, cfg, store)
    if mirror_agent:   # ahead of the briefing, which can fill the 10,000-character context on its own
        out = _with_notes("session_start", out, None, None) or {}
        hso = dict(out.get("hookSpecificOutput") or {"hookEventName": hooklib.HOOK_EVENT_NAMES["session_start"]})
        hso["additionalContext"] = (mirror_agent + ("\n\n" + str(hso["additionalContext"])
                                                    if hso.get("additionalContext") else ""))[:10000]
        out["hookSpecificOutput"] = hso
    out = _with_notes("session_start", out, None, user_note)
    selfguard.commit(store, state)
    try:
        store.set_ledger_mark(mark)
    except Exception:  # noqa: BLE001 - the notice repeats next session rather than breaking this one
        pass
    return out


def pre_tool_use(payload: dict[str, Any], cfg: Config, store: LedgerStore) -> dict[str, Any] | None:
    """The gate, plus two notices that never deny: a call that writes the monitor's own ledger or config, and a
    config that changed since the last call (checked first, so ``gate.tools = []`` cannot hide its own change)."""
    sid = _session(payload)
    notice, state = _config_notice(cfg, store, sid)
    tool = str(payload.get("tool_name") or "")
    target = None
    try:
        target = selfguard.protected_target(tool, payload.get("tool_input") or {}, cfg)
    except Exception:  # noqa: BLE001
        target = None
    if target:
        ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
        store.log_intervention({"kind": "monitor_tamper", "what": "protected_write", "target": target, "tool": tool,
                                "session_id": sid, "tool_use_id": payload.get("tool_use_id"), "agent_id": payload.get("agent_id"),
                                "detail": str(ti.get("command") or ti.get("file_path") or ti.get("notebook_path") or "")[:300]})
    output = _pre_tool_use(payload, cfg, store)
    user_note = notice
    if target:
        user_note = ((notice + "\n") if notice else "") + f"Epistemic monitor: the agent is writing {target} ({tool})."
    out = _with_notes("pre_tool_use", output, selfguard.advisory_text(target) if target else notice, user_note)
    selfguard.commit(store, state)   # only now: a gate that raised or was killed leaves the notice to the next call
    return out

HANDLERS: dict[str, hooklib.Handler] = {
    "session_start": session_start, "session_end": session_end,
    "user_prompt_submit": user_prompt_submit, "pre_tool_use": pre_tool_use,
    "post_tool_use": post_tool_use, "post_tool_use_agent": post_tool_use_agent,
    "post_tool_batch": post_tool_batch, "stop": stop,
    "pre_compact": pre_compact, "post_compact": post_compact,
    "subagent_start": subagent_start, "subagent_stop": subagent_stop,
}
