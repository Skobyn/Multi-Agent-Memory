"""`em-hook doctor`: one real call per configured component, so a user can see that the keys and
providers work before trusting the gate to a session. Prints one line per check; exit 1 if any
required check fails (the decision model and the advisor; the extractor and embeddings warn only)."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from typing import Any

from . import __version__
from .config import Config, load_config
from .schema import Entry

KEY_VARS = ("TYPESAFE_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")


def _mask(v: str) -> str:
    return (v[:4] + "…" + v[-3:]) if len(v) > 10 else "set"


def _timed(fn):
    t0 = time.monotonic()
    out = fn()
    return out, int((time.monotonic() - t0) * 1000)


def _ledger_file(cfg: Config) -> tuple[bool | None, str]:
    """Reads ledger.jsonl directly: opening the store would repair the index, and doctor only reports."""
    if not cfg.ledger_path.exists():
        return None, "no ledger.jsonl yet"
    total = bad = 0
    with open(cfg.ledger_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                total += 1
                try:
                    bad += not isinstance(json.loads(line), dict)
                except ValueError:
                    bad += 1
    return bad == 0, f"{total} events" + (f", {bad} of them unreadable (skipped)" if bad else "")


def _index_file(cfg: Config) -> tuple[bool | None, str]:
    if not cfg.index_path.exists():
        return None, "no index.db yet"
    conn = sqlite3.connect(cfg.index_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        verdict = conn.execute("PRAGMA quick_check(1)").fetchone()[0]
        rows = conn.execute("SELECT json FROM entries WHERE status<>'unreadable'").fetchall()
    finally:
        conn.close()
    for (raw,) in rows:
        try:
            Entry.from_dict(json.loads(raw))
        except (ValueError, KeyError, TypeError, AttributeError):
            return False, "holds an unreadable entry; the next hook rebuilds it from ledger.jsonl"
    return verdict == "ok", f"{len(rows)} entries" if verdict == "ok" else f"damaged: {verdict}"


def run_checks(cfg: Config) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str, required: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, "required": required})

    add("python", sys.version_info >= (3, 10), f"{sys.version.split()[0]}")
    add("data dir", True, str(cfg.data_dir), required=False)
    for problem in cfg.problems:
        add("config", False, problem)
    for name, check in (("ledger", _ledger_file), ("index", _index_file)):
        try:
            ok, detail = check(cfg)
        except (OSError, ValueError, sqlite3.Error) as e:
            ok, detail = False, f"{type(e).__name__}: {str(e)[:160]}"
        add(name, ok, detail)
    present = {k: _mask(os.environ[k]) for k in KEY_VARS if os.environ.get(k)}
    add("keys in environment", None, ", ".join(f"{k}={v}" for k, v in present.items()) or "none (a proxy or the CLI's own sign-in may still serve the calls)", required=False)

    # decision model: one Noul question
    dm_cfg = cfg.section("decision_model")
    label = f"decision model {dm_cfg.get('provider')}:{dm_cfg.get('model')}"
    try:
        from .decision_model import make_decision_model
        dm = make_decision_model(dm_cfg, cfg.section("extractor"))
        r, ms = _timed(lambda: dm.noul("Is the statement about a database?", {"statement": "Use PostgreSQL as the primary database."},
                                       {"true": "It names or concerns a database.", "false": "It does not."}))
        add(label, r.p_true >= 0.5, f"p={r.p_true:.2f} in {ms} ms (expected p ≥ 0.5)")
    except Exception as e:  # noqa: BLE001
        add(label, False, f"{type(e).__name__}: {str(e)[:160]}")

    # advisor and extractor: one tiny completion each
    for role, required in (("advisor", True), ("extractor", False)):
        sec = cfg.section(role)
        label = f"{role} {sec.get('provider')}:{sec.get('model')}"
        try:
            from .llm import make_llm
            llm = make_llm(sec)
            comp, ms = _timed(lambda: llm.complete("Reply with exactly the word OK and nothing else.", "Ready?", max_tokens=5))
            ok = "ok" in comp.text.lower()
            add(f"{label} (resolved {llm.name})", ok, f"{comp.text.strip()[:30]!r} in {ms} ms", required=required)
        except Exception as e:  # noqa: BLE001
            add(label, False, f"{type(e).__name__}: {str(e)[:160]}", required=required)

    # embeddings
    emb = cfg.section("embeddings")
    label = f"embeddings {emb.get('provider')}:{emb.get('model')}"
    if emb.get("provider") == "none":
        add(label, None, "disabled (scope + keyword retrieval only)", required=False)
    else:
        try:
            from .embeddings import make_embedder
            vec, ms = _timed(lambda: make_embedder(emb).embed(["ping"])[0])
            add(label, bool(vec), f"{len(vec)} dims in {ms} ms", required=False)
        except Exception as e:  # noqa: BLE001
            add(label, False, f"{type(e).__name__}: {str(e)[:160]}", required=False)
    add("gate", bool(cfg.get("gate", "enforce", True)), "enforce=" + str(cfg.get("gate", "enforce", True)) +
        f", deny_budget={cfg.get('gate', 'deny_budget', 5)}", required=False)
    try:
        from .coverage import coverage_for
        cov = coverage_for(cfg)
        if cov is None:
            add("gate coverage", None, "no transcript for this project yet", required=False)
        else:
            add("gate coverage", cov["missing"] == 0,
                f"{cov['missing']} of {cov['gated_tool_calls']} gated calls in the latest session had no gate record"
                + (f" (first {cov['first_missed']['tool_use_id']}; run `ledger coverage`)" if cov["missing"] else ""),
                required=False)
    except Exception as e:  # noqa: BLE001
        add("gate coverage", None, f"unavailable: {type(e).__name__}", required=False)
    return checks


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    print(f"epistemic-monitor {__version__} doctor")
    checks = run_checks(cfg)
    failed = False
    for c in checks:
        mark = "PASS" if c["ok"] else ("FAIL" if c["ok"] is False else "INFO")
        if c["ok"] is False and c["required"]:
            failed = True
        elif c["ok"] is False:
            mark = "WARN"
        print(f"  {mark:4} {c['name']}: {c['detail']}")
    print("RESULT:", "FAIL (a required component is not working)" if failed else "PASS")
    return 1 if failed else 0
