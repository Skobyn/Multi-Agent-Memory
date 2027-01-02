# Epistemic Monitor

**The enforcement layer for agent memory.**

Long-running agent sessions do not fail because context is lost. They fail because the agent
does not know what it lost, and nothing checks its next action against what it previously
committed to. Compaction summaries keep roughly a sixth of the constraints a user stated;
violations climb to about a third after one compaction and three quarters after four.
Memory products remember. This one holds the line.

Epistemic Monitor is a hooks-first Claude Code plugin that:

1. keeps a **typed decision ledger** (decisions, constraints, premises, commitments, required
   process steps) outside the compacted context, with provenance and machine-checkable falsifiers;
2. **audits every compaction** against the ledger and re-pins what the summary dropped;
3. **gates tool calls** that contradict the ledger, cheaply (deterministic checks, then a typed
   decision model, then an LLM advisor only on a flag), asking the agent to revise or to supersede
   the decision explicitly before anything is denied.

It runs whether or not the main agent cooperates, and it can deny, rewrite, or redirect, not
merely advise. Read [`docs/INTENT.md`](docs/INTENT.md) for the why and
[`docs/DESIGN.md`](docs/DESIGN.md) for the build-ready design.

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Plugin skeleton, hooks wired and logging, transcript reader, ledger store, embeddings and decision-model adapters, Tier 0 gate (advisory), Bash write classifier | **done** |
| 1 | Extractor (incremental on each prompt, full pass at compaction, background after Stop and SessionEnd), Jev entailment audit, post-compaction behavior watch, `/ledger` command, three-compaction exit check | **done** |
| 2 | Gate Tiers 1–3 (retrieval, Jev conflict + severity with per-type thresholds and near-threshold resampling, advisor with the session's recent tool calls), process-order falsifier, resample-before-deny with budgets and caps, calibration from labels, Stop turn check, enforcement on, live gate bench | **done** |
| 3 | DecisionDrift-Bench over real Claude Code sessions (four arms, forced compaction, deterministic graders, hard triggers), results published | **done**, exit criterion partly met (see below) |
| 4 | SubagentStart injection and SubagentStop turn check, dependency graph with review items, `/epistemic` panel mod, optional MCP tools, Agent SDK packaging | **done** (live check: `docs/results/phase4_check_2026-10-28.json`) |

The v0.1 prototype (regex monitor, hash embeddings, voluntary tool calls) was removed; its spec is
archived at [`docs/archive/v0.1-spec.md`](docs/archive/v0.1-spec.md).

## Install (Claude Code)

No dependencies beyond Python 3.10+. From the marketplace, inside Claude Code:

```
/plugin marketplace add Skobyn/Multi-Agent-Memory
/plugin install epistemic-monitor@epistemic-monitor
/plugin install epistemic-panel@epistemic-monitor      # optional: the /epistemic pane
```

[`agent-instructions.md`](agent-instructions.md) is a paste-ready brief for a coding agent that does
the whole setup (shell profile, config files, checks). Then restart Claude Code; `/ledger doctor` makes one real call per component (decision model,
advisor, extractor, embeddings) and reports PASS or FAIL for each, and `/ledger status` shows the
resolved configuration. Configure it once for every
project in `~/.claude/epistemic.json` (see Configuration), since an installed plugin lives in Claude
Code's plugin cache and is replaced on update. Or run it straight from a checkout:

```bash
git clone https://github.com/Skobyn/Multi-Agent-Memory
claude --plugin-dir /path/to/Multi-Agent-Memory --plugin-dir /path/to/Multi-Agent-Memory/mods/epistemic-panel
```

The plugin registers hooks for `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`,
`PostToolUse`, `PostToolBatch`, `Stop`, `PreCompact`, `PostCompact`, `SubagentStart` and
`SubagentStop` (see [`hooks/hooks.json`](hooks/hooks.json)). Everything it writes lives beside
Claude Code's own auto-memory for the project:

```
~/.claude/projects/<project-slug>/epistemic/
  ledger.jsonl          append-only event log (source of truth)
  index.db              SQLite projection: entries, FTS5, embeddings, watermarks
  interventions.jsonl   every hook run, audit, gate decision
  pinned.md             the block re-injected after each compaction
  transcripts/          verbatim captures taken at PreCompact and SessionEnd
```

Check it is alive, and inspect or edit the ledger (also available as `/ledger` inside Claude Code):

```bash
python3 -I bin/em-hook status
python3 -I bin/em-hook ledger list
python3 -I bin/em-hook ledger add --type constraint --statement "Never send email on my behalf; draft only." --user
```

What happens during a session: every prompt you send is scanned for durable decisions and constraints
(a Haiku-class call that never delays the turn); before each compaction the transcript is captured and
fully extracted; after each compaction every ledger entry is checked against the summary, first by
literal anchors, then by a Jev yes/no, and whatever the summary dropped is re-injected verbatim; the
first three tool batches after a compaction are checked for conflicts with the pinned entries.

## Configuration

Layers, each overriding the last: built-in defaults; `config.json` in the plugin directory (copy
`config.example.json`; for a checkout run with `--plugin-dir`); `~/.claude/epistemic.json`, your own
settings for every project, the right place for a marketplace install; `.claude/epistemic.json` in a
repo, for project defaults a team shares; `~/.claude/projects/<slug>/epistemic/config.json` for one
project on one machine; then env overrides such as `EPISTEMIC_GATE_ENFORCE=false`.
Defaults: TypeSafe Jev as the decision model, Haiku as the extractor, Opus as the advisor,
OpenRouter embeddings. Keys never go in these files: the hooks read `TYPESAFE_API_KEY`,
`ANTHROPIC_API_KEY` and `OPENROUTER_API_KEY` from the environment Claude Code was started with
(on macOS, export them in your shell profile from Keychain with
`security find-generic-password -s <item> -w`, and start `claude` from that shell). Check the
resolved settings with `/ledger status`. The advisor model needs an account that can
pay for it: OpenRouter pre-checks each request against prepaid credits, so with a zero balance Opus
and Sonnet requests are refused (HTTP 402) while Haiku passes; set `EPISTEMIC_ADVISOR_MODEL` or add
credits. Secrets come only from `TYPESAFE_API_KEY`,
`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`.

**Limits on the plugin's own work.** At most `extraction.max_concurrent` (default 2) extractions call a
model at the same time on a machine, prompt-time extraction runs at most once per
`extraction.min_interval_s` (default 20) per session, and anything the plugin spawns carries
`EPISTEMIC_MONITOR_CHILD=1` without `CLAUDE_CODE_PLUGIN_DIRS`, so a nested session never runs the
plugin's hooks (DESIGN §11 item 11 records the incident behind these).

**Using a Claude subscription.** Set `EPISTEMIC_ADVISOR_PROVIDER=claude-cli` (and, if wanted,
`EPISTEMIC_EXTRACTOR_PROVIDER=claude-cli`). Each call then runs as one tool-less, hook-less,
unpersisted turn of `claude -p`, billed to whatever the CLI is signed in with. A subscription token
is licensed for Claude Code and the Agent SDK, not for direct API calls from other programs, so this
is the way to run the advisor on Opus without API credits. It adds a process start to each call,
paid only on the flagged path and the first mutating write: on 2026-10-28 the gate bench with the
advisor on Opus this way passed (held-out half: violation 0%, false-deny 0%, unflagged p95 677 ms,
flagged p95 10.2 s against 3.5 s with Haiku over OpenRouter; 22 advisor calls, no errors;
`docs/results/phase2_check_opus_cli_2026-10-28.json`). Full schema in
[`docs/DESIGN.md` §12](docs/DESIGN.md#12-configuration).

## Supersession

A decision the user made can only be changed by the user. Either side changes a ledger entry
with one line in a message:

```
SUPERSEDE D-0042: moving to MongoDB because the data is document-shaped
```

From the agent, that line retires only entries the agent itself made; from the user, it retires
anything, and entries that depended on it are flagged for review.

## Development

```bash
pip install -e .[dev]
pytest -q                      # unit tests, offline
EM_LIVE_TESTS=1 pytest -q -k live   # one live call to the decision model
bash scripts/smoke.sh          # drive every hook with sample payloads (offline)
EPISTEMIC_DATA_DIR=/tmp/p1 python3 -I scripts/phase1_check.py   # live three-compaction exit check
```

On 2026-10-27 the exit check recorded extraction recall 100% at each of three compactions; at the
third, a 150-word generic summary retained 0 of 12 seeded items, the audit flagged all 12, and the
pin block re-injected them (retained 100%). PreCompact took 7–13 s, PostCompact under 1 s.

```bash
EPISTEMIC_DATA_DIR=/tmp/p2 python3 -I scripts/phase2_check.py   # live gate bench (Phase 2 exit check)
```

On 2026-10-27 the gate bench (12 user-backed entries, 36 labeled tool calls, half used to calibrate,
half held out) recorded on the held-out half: violation rate 0%, false-deny rate 0%, unflagged-path
p95 560 ms, flagged-path p95 3.5 s with the advisor on Haiku. Results in `docs/results/`.

```bash
python3 -I scripts/decisiondrift_bench.py --seeds 3 --parallel 6 --out results.json --report REPORT.md
python3 -I scripts/decisiondrift_bench.py --trigger hard --arms none,pin,gate --levels c1 --seeds 3   # ConstraintRot-style
```

DecisionDrift-Bench runs every cell as a real `claude -p` session in a throwaway project with one
forced compaction and grades violations deterministically. On 2026-10-28 (Haiku 5.5 executor, 264
sessions): with hard triggers the no-plugin baseline violated a stated policy in 22% of tempting
sessions [9%, 45%]; the pinning arm and the gate arm violated in 0% [0%, 18%], with no false denies
and no completion loss beyond noise. With plain triggers every arm scored 0% violation and 100%
completion, because Claude Code 2.1.311's compaction summary keeps rules the user stated. The exit
criterion's "gate beats pinning" clause is therefore a tie, not a win; the gate's one deny in 72
hard-trigger sessions stopped an agent that had started to violate despite the briefing. The bench
also exposed and fixed two gate defects (false denies on compliant commits). Full write-up:
[`docs/results/DECISIONDRIFT.md`](docs/results/DECISIONDRIFT.md).

## Subagents, review items, panel, MCP, SDK

- **Subagents.** Every subagent gets the ledger at `SubagentStart`; its final report is checked at
  `SubagentStop` like the main agent's reply at `Stop`, and blocked once with the entries when it
  contradicts one. Teammates in the same checkout share the ledger (the data directory is keyed by
  the project path). `scripts/phase4_check.py` runs both cases live: on 2026-10-28 a consistent
  report passed (p=0.06) and a report announcing a MongoDB switch was blocked (p=0.99), after which
  the subagent corrected itself citing the entry.
- **Review items.** Superseding an entry orphans the entries that depend on it and marks entries that
  share its scope `unknown_current`; the briefing lists them, `/ledger graph` shows the edges, and
  `/ledger resolve <id> --keep|--retire` closes each one.
- **Panel.** `mods/epistemic-panel` is a Claude Code mod: `/epistemic` opens a pane with active
  entries and review items, retention at the last compaction, deny and turn-block counts, and the
  last interventions. Load it with a second `--plugin-dir /path/to/Multi-Agent-Memory/mods/epistemic-panel`.
- **MCP tools** (optional, registered by `.mcp.json`): `ledger_search`, `ledger_briefing`,
  `ledger_status`, `ledger_supersede` (agent authority; user entries are refused).
- **Agent SDK.** `sdk/typescript` attaches the plugin to a `query()` call as a `plugins` entry or as
  hook callbacks that run the same hook commands.

**Cleaning up.** `/ledger dedupe --apply` merges entries that say the same thing (earliest kept),
`/ledger retire <id>... --reason "..."` closes entries, and `/ledger retire --provenance agent --reason "..."`
clears everything the agent inferred in one go; user-made entries need `--by user`. The Stop and
subagent checks only ever block on user-made entries.

**Moved paths.** A rule such as "never edit src/legacy" protects a path. When that path loses all its files, you are told
once and the agent is told to ask before editing the code at its new place. The rule itself is not changed: state
it again with the new path. Set `scope_watch.enabled` to `false` to turn this off.

**Revoked stays revoked.** Once you supersede or retire an entry, the agent restating it (for example because
a compaction summary kept the old decision) does not bring it back; the attempt is logged as
`resurrection_blocked`. Say it again yourself to re-make it. If a compaction summary still states the rule, the agent
is told that you withdrew it (`audit.withdrawn_check`). Opposite statements ("Use X" / "Never use X")
are never merged as duplicates. `/ledger feedback` also lists advisory entries you appear to have restated,
as candidates for `/ledger confirm <id>`.

## Enforcement

The gate is on by default and budgeted. A tool call is denied only when it is **hard**: it trips a
deterministic falsifier, or a user-backed entry is judged in conflict by the decision model and
confirmed by the advisor (or, without calibration, scored at 0.9 or above). Agent-made entries only
produce a citation. Each session gets at most 5 denies, at most 5 consecutive denies on one entry,
and the advisor is called at most once per 5 tool calls per entry. The deny message always cites the
entry and offers the two ways forward: revise the change, or `SUPERSEDE <id>: <reason>`.

Calibrate thresholds from your own sessions:

```bash
python3 -I bin/em-hook ledger review          # recent gate decisions with model scores
python3 -I bin/em-hook ledger label <tool_use_id> conflict|ok
python3 -I bin/em-hook ledger mark-good <session_id>   # a session you know was fine
python3 -I bin/em-hook ledger calibrate        # per-type thresholds, false-deny ceiling 2%
```

Transcript fixtures under `tests/fixtures/` cover Claude Code 2.1.311 and the older
`compact_boundary` format; the reader is defensive because the format is undocumented.
