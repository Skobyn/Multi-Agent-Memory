"""`em-hook doctor`: one real call per configured component, so a user can see that the keys and
providers work before trusting the gate to a session. Prints one line per check; exit 1 if any
required check fails (the decision model and the advisor; the extractor and embeddings warn only)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, claude_config_dir, load_config, project_slug
from .project import worktree_dirs

KEY_VARS = ("TYPESAFE_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")


def _mask(v: str) -> str:
    return (v[:4] + "…" + v[-3:]) if len(v) > 10 else "set"


def _timed(fn):
    t0 = time.monotonic()
    out = fn()
    return out, int((time.monotonic() - t0) * 1000)


def _names_subdirectory(root: Path, suffix: str) -> bool:
    """Is ``suffix`` the slug of a directory that exists below ``root``? ``app-mobile`` beside ``app`` is not."""
    try:
        children = [d for d in os.scandir(root) if d.is_dir(follow_symlinks=False)]
    except OSError:
        return False
    for d in children:
        slug = project_slug(d.name)
        if suffix == slug or (suffix.startswith(slug + "-") and _names_subdirectory(Path(d.path), suffix[len(slug) + 1:])):
            return True
    return False


def stray_ledgers(cfg: Config, certain: bool = False) -> list[tuple[str, int]]:
    """Ledgers filed under a path below this project or under one of its worktrees. Reported, never merged: slugs
    are ambiguous (``app-api`` may be ``app/api`` or a project of its own). ``certain`` keeps only a recorded worktree or an existing subdirectory."""
    out: list[tuple[str, int]] = []
    base = claude_config_dir() / "projects"
    prefix = project_slug(cfg.cwd) + "-"
    found = {p for p in base.glob(prefix + "*/epistemic/ledger.jsonl")
             if not certain or _names_subdirectory(cfg.cwd, p.parent.parent.name[len(prefix):])}
    found |= {base / project_slug(d) / "epistemic" / "ledger.jsonl" for d in worktree_dirs(cfg.cwd)}
    for path in sorted(p for p in found if p != cfg.ledger_path):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                n = sum('"event": "entry_add"' in line and '"source": "user"' in line for line in fh)
        except OSError:
            continue
        if n:
            out.append((str(path.parent), n))
    return out


def run_checks(cfg: Config) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool | None, detail: str, required: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, "required": required})

    add("python", sys.version_info >= (3, 10), f"{sys.version.split()[0]}")
    add("data dir", True, str(cfg.data_dir), required=False)
    stray = stray_ledgers(cfg)
    if stray:
        add("other ledgers", None, "earlier versions kept a separate ledger per subdirectory or worktree; these are not "
            "read for this project (some may belong to another project): "
            + ", ".join(f"{p} ({n} user entries)" for p, n in stray[:5]) + (" …" if len(stray) > 5 else ""), required=False)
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
