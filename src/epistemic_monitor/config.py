"""Configuration (DESIGN.md §12) and on-disk layout (DESIGN.md §2).

Precedence, lowest to highest: built-in defaults, ``config.json`` in the
plugin directory, ``~/.claude/epistemic.json`` (the user's own, surviving
plugin updates), the repo's ``.claude/epistemic.json``, the per-project
``config.json`` in the data directory, then ``EPISTEMIC_<SECTION>_<KEY>``
environment variables.
Secrets never live in config files; they come from ``TYPESAFE_API_KEY``,
``ANTHROPIC_API_KEY`` and ``OPENROUTER_API_KEY``.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .project import linked_project, project_root

DEFAULTS: dict[str, dict[str, Any]] = {
    "decision_model": {
        "provider": "typesafe",  # typesafe | llm
        "model": "jev-latest",
        "timeout_ms": 1500,
        "max_rps": 20,
        "max_question_tokens": 32000,
        "fallback": "llm",  # llm | skip
        "base_url": "https://api.typesafe.ai",
    },
    # provider: anthropic | openrouter | auto (Anthropic when ANTHROPIC_API_KEY is set, else OpenRouter)
    "extractor": {"provider": "auto", "model": "claude-haiku-5-5", "timeout_ms": 30000},
    "advisor": {"provider": "auto", "model": "claude-opus-5-5", "timeout_ms": 20000},
    "embeddings": {
        "provider": "openrouter",  # openrouter | local | none
        "model": "openai/text-embedding-3-small",
        "base_url": "https://openrouter.ai/api/v1",
        "timeout_ms": 10000,
    },
    "gate": {
        "enforce": True,                      # Phase 2: deny user-backed conflicts (budgeted)
        "inflight_wait_s": 8,                 # before denying on a user entry, wait this long for an in-flight
                                              # extraction of the user's latest prompt (it may revise the entry)
        "subagent_handoff": True,             # tell the lead which entries a subagent's calls were denied on
        "subagent_handoff_advisories": False, # ... and the advisory flags too
        "enforce_uncalibrated_min_p": 0.9,    # without calibration, model-only conflicts deny only at p >= this
        "tau_default": 0.75,
        "tau_by_type": {"process": 0.6, "commitment": 0.6},
        "deny_budget": 5,
        "false_deny_alpha": 0.05,
        "cooldown_steps": 5,
        "max_consecutive_denies": 5,
        "authorization_shaped_to_advisor": True,
        "tools": ["Edit", "Write", "MultiEdit", "NotebookEdit", "Bash"],
        "candidates_max": 6,
        "authority_reserved_max": 3,          # of those, slots kept for user constraint/process/commitment entries
        "max_diff_chars": 120000,             # ≈32K tokens, the decision model's per-question default
        "tier2_time_budget_s": 1.5,
        "tier3_time_budget_s": 20,
        "resample_band": 0.1,
        "resample_n": 2,
        "cycle_window": 10,
        "stagnation_run": 7,
        "first_write_advisor": True,
        "stop_check": True,
        "stop_threshold": 0.8,
        "subagent_check": True,
        "advisor_slice_turns": 12,
        "history_max": 60,
        "authority_check": True,              # deny Bash ledger ops with user authority the user's turn did not ask for
    },
    # Premise drift (MemTrace-style validity check): off by default; agent/summary premises only.
    "drift": {"enabled": False, "time_budget_s": 0.2, "max_paths": 10},
    "pinning": {"max_entries": 25, "max_chars": 10000, "mirror_memory_md": True},
    "audit": {
        "entailment_check": True, "entailment_threshold": 0.5, "entailment_time_budget_s": 10,
        "behavior_watch": True, "behavior_watch_batches": 3, "behavior_watch_threshold": 0.6,
    },
    "extraction": {
        "incremental": True, "dedup_cosine": 0.92, "min_confidence": 0.5,
        "max_chars_per_call": 24000, "max_calls": 6,
        "full_time_budget_s": 40, "incremental_time_budget_s": 20,
        "background_on_session_end": True, "on_stop": True, "stop_min_chars": 200,
        "max_concurrent": 2,        # machine-wide cap on extractions that call a model at the same time
        "min_interval_s": 20,       # per-session debounce for prompt-time extraction
        "pending_prompts_max": 8,   # user prompts a debounced/busy run skipped, kept for the next run or Stop
    },
    "logging": {"shadow_mode": True, "level": "info"},
}

_ENV_PREFIX = "EPISTEMIC_"
PROJECT_DIR_VAR = _ENV_PREFIX + "PROJECT_DIR"


def project_slug(cwd: str | os.PathLike[str]) -> str:
    """Replicate Claude Code's project directory slug: non-alphanumerics become '-'.

    ``/home/user/Multi-Agent-Memory`` -> ``-home-user-Multi-Agent-Memory``.
    """
    return re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def claude_config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude"))


def _claude_config_dir(environ: dict[str, str]) -> Path:
    return Path(environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude")).expanduser()


def data_dir_for(cwd: str | os.PathLike[str]) -> Path:
    """Where this project's ledger lives (DESIGN.md §2)."""
    override = os.environ.get(_ENV_PREFIX + "DATA_DIR")
    if override:
        return Path(override).expanduser()
    return claude_config_dir() / "projects" / project_slug(cwd) / "epistemic"


def project_link(session_dir: Path, environ: dict[str, str]) -> Path:
    """Records which project a worktree session belongs to; SessionStart writes it (see ``load_config``)."""
    return _claude_config_dir(environ) / "projects" / project_slug(session_dir) / "epistemic-project"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_json_file(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except ValueError:
        return value


def _env_overrides(environ: dict[str, str]) -> dict:
    """``EPISTEMIC_GATE_TAU_DEFAULT=0.8`` -> ``{"gate": {"tau_default": 0.8}}``.

    The section is the first token after the prefix; the rest is the key.
    Keys are matched case-insensitively against known defaults so that
    multi-word keys (``MAX_RPS``) resolve correctly.
    """
    out: dict = {}
    for name, raw in environ.items():
        if not name.startswith(_ENV_PREFIX) or name == _ENV_PREFIX + "DATA_DIR":
            continue
        rest = name[len(_ENV_PREFIX):].lower()
        # Longest section prefix wins so ``decision_model_max_rps`` resolves correctly.
        section = next((s for s in sorted(DEFAULTS, key=len, reverse=True) if rest.startswith(s + "_")), None)
        if section is None:
            continue
        key = rest[len(section) + 1:]
        if not key:
            continue
        known = {k.lower(): k for k in DEFAULTS[section]}
        out.setdefault(section, {})[known.get(key, key)] = _coerce(raw)
    return out


@dataclass
class Config:
    values: dict[str, dict[str, Any]]
    cwd: Path
    data_dir: Path
    # the merged file layers without environment overrides: what selfguard fingerprints, so parallel sessions with
    # different EPISTEMIC_* env do not report a change to each other on every call (review 2026-11-19)
    file_values: dict[str, Any] = field(default_factory=dict)
    session_dir: Path | None = None   # where the session started, when that is a linked worktree of ``cwd``
    call_dir: Path | None = None      # where this hook's tool call runs; ``cd`` and worktree subagents move it

    # ---- paths (DESIGN.md §2) ----
    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "ledger.jsonl"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def interventions_path(self) -> Path:
        return self.data_dir / "interventions.jsonl"

    @property
    def pinned_path(self) -> Path:
        return self.data_dir / "pinned.md"

    @property
    def calibration_path(self) -> Path:
        return self.data_dir / "calibration.json"

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def memory_md_path(self) -> Path:
        return self.data_dir.parent / "memory" / "MEMORY.md"

    def section(self, name: str) -> dict[str, Any]:
        return self.values[name]

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.values.get(section, {}).get(key, default)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)


def plugin_root(environ: dict[str, str] | None = None) -> Path:
    """The plugin directory: CLAUDE_PLUGIN_ROOT when Claude Code runs a hook, else this checkout."""
    env = os.environ if environ is None else environ
    root = env.get("CLAUDE_PLUGIN_ROOT")
    return Path(root).expanduser() if root else Path(__file__).resolve().parents[2]


def load_config(cwd: str | os.PathLike[str] | None = None,
                environ: dict[str, str] | None = None) -> Config:
    """Config for one project. ``cwd`` is the project root, by default the session's (``CLAUDE_PROJECT_DIR``, or
    ``EPISTEMIC_PROJECT_DIR``, which SessionStart exports for the CLI in Bash calls), else the current directory. A
    linked git worktree resolves to its main checkout: one repository, one ledger."""
    env = dict(os.environ if environ is None else environ)
    session_dir = Path(cwd or env.get("CLAUDE_PROJECT_DIR") or env.get(PROJECT_DIR_VAR) or os.getcwd()).resolve()
    cwd_path = Path(project_root(session_dir))
    link = project_link(session_dir, env)
    if cwd_path == session_dir and link.is_file():   # the session's worktree was removed while it ran
        project = os.fsdecode(link.read_bytes())
        cwd_path = Path(project) if linked_project(session_dir, project) else cwd_path
    data_dir = data_dir_for(cwd_path) if environ is None else (
        Path(env[_ENV_PREFIX + "DATA_DIR"]).expanduser() if _ENV_PREFIX + "DATA_DIR" in env
        else claude_config_dir() / "projects" / project_slug(cwd_path) / "epistemic")
    data_dir = cwd_path / data_dir   # a relative EPISTEMIC_DATA_DIR must not follow the shell either
    values = copy.deepcopy(DEFAULTS)
    values = _deep_merge(values, _load_json_file(plugin_root(env) / "config.json"))
    values = _deep_merge(values, _load_json_file(_claude_config_dir(env) / "epistemic.json"))
    values = _deep_merge(values, _load_json_file(cwd_path / ".claude" / "epistemic.json"))
    values = _deep_merge(values, _load_json_file(data_dir / "config.json"))
    file_values = copy.deepcopy(values)
    values = _deep_merge(values, _env_overrides(env))
    return Config(values=values, cwd=cwd_path, data_dir=data_dir, file_values=file_values,
                  session_dir=session_dir, call_dir=session_dir)
