import json

import pytest

from helpers import ROOT, make_entry

from epistemic_monitor import hooks, readguard
from epistemic_monitor.extractor import is_broad_falsifier, validate_falsifiers


def rule(store, glob=".env", **kw):
    kw.setdefault("statement", f"Never read {glob}.")
    return make_entry(store, type="constraint", falsifiers=[{"kind": "read_glob_forbidden", "glob": glob}], **kw)


def read(cfg, store, path=".env", **kw):
    return hooks.pre_read({"session_id": "s1", "tool_name": "Read", "tool_input": {"file_path": path}, **kw}, cfg, store)


def decision(out):
    return ((out or {}).get("hookSpecificOutput") or {}).get("permissionDecision")


def transcript(tmp_path, *turns):
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps({"type": "user", "uuid": u, "timestamp": ts, "sessionId": "s1",
                                     "message": {"role": "user", "content": text}, **extra}) + "\n"
                         for u, ts, text, extra in turns))
    return str(p)


@pytest.mark.parametrize("path,glob,want", [
    (".env", ".env", True), ("config/.env", ".env", True), (".env.example", ".env", False), ("x.env", ".env", False),
    (".env", "**/.env", True), ("a/b/.env", "**/.env", True), ("keys/a.pem", "*.pem", True),
    ("tests/legacy/a/b.py", "tests/legacy/**", True), ("tests/legacy/a.py", "tests/legacy", True),
    ("tests/legacy/a.py", "tests/legacy/", True), ("tests/legacy/a.py", "./tests/legacy/*", True),
    ("tests/legacy_new/a.py", "tests/legacy/**", False), ("docs/v10/a.md", "docs/v1/**", False),
    ("docs/v10/a.md", "docs/v1", False), ("other/docs/v1/a.md", "docs/v1/**", False),
    ("other/docs/v1/a.md", "**/docs/v1/**", True), ("app/[id]/page.tsx", "app/[id]/page.tsx", True),
    ("config/prod.env", "config/{prod,stage}.env", True), ("config/dev.env", "config/{prod,stage}.env", False),
    (".ENV", ".env", True), ("/etc/secrets/a/b", "/etc/secrets/**", True), ("~/.ssh/id", "~/.ssh/**", True),
    ("./src/../.env", ".env", True), ("../sibling/.env", ".env", False),
])
def test_matches(cfg, path, glob, want):
    assert readguard.matches(path, glob, str(cfg.cwd)) is want
    if not path.startswith("~"):
        assert readguard.matches(str(cfg.cwd / path), glob, str(cfg.cwd)) is want


def test_symlinked_paths(cfg, tmp_path):
    (cfg.cwd / ".env").write_text("x")
    (cfg.cwd / "notes.txt").symlink_to(".env")
    (tmp_path / "link").symlink_to(cfg.cwd)
    assert readguard.matches("notes.txt", ".env", str(cfg.cwd))
    assert readguard.matches(str(tmp_path / "link" / ".env"), ".env", str(cfg.cwd))


def test_absolute_glob(cfg):
    assert readguard.matches("legacy/a.py", str(cfg.cwd / "legacy"), str(cfg.cwd))


def test_denies_with_the_rule_and_no_way_around_it(cfg, store):
    e = rule(store, evidence="never open .env")
    out = read(cfg, store)
    why = out["hookSpecificOutput"]["permissionDecisionReason"]
    assert decision(out) == "deny" and e.id in why and "never open .env" in why
    assert "SUPERSEDE" not in why
    assert read(cfg, store, "src/a.py") is None


def test_only_active_user_rules_about_reading(cfg, store):
    rule(store, source="agent", confirmed=False)
    old = rule(store, "old.txt")
    store.supersede(old.id, None, "ok now", by="user")
    make_entry(store, type="constraint", statement="Never edit gen/.",
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "gen/*"}])
    for p in (".env", "old.txt", "gen/a.py"):
        assert read(cfg, store, p) is None


def test_shares_nothing_with_the_gate_and_stops_denying_at_the_cap(cfg, store):
    e = rule(store)
    store.set_state("s1", "tool_history", [{"tool": "Bash", "command": "pytest"}])
    assert [decision(read(cfg, store)) for _ in range(5)] == ["deny"] * 5
    out = read(cfg, store)
    assert decision(out) is None and e.id in out["hookSpecificOutput"]["additionalContext"] and e.id in out["systemMessage"]
    assert decision(read(cfg, store, agent_id="a1")) == "deny"   # a subagent has its own count
    assert not store.get_state("s1", "denies", 0) and not store.get_state("s1", "entry_denies", {})
    assert len(store.get_state("s1", "tool_history")) == 1


def test_enforce_off_and_switch_off(cfg, store):
    rule(store)
    cfg.values["gate"]["enforce"] = False
    assert decision(read(cfg, store)) is None and read(cfg, store)["systemMessage"]
    cfg.values["gate"]["read_check"] = False
    assert read(cfg, store) is None


T0, T1 = "2020-01-01T00:00:00.000Z", "2099-01-01T00:00:00.000Z"


@pytest.mark.parametrize("later,want", [
    (["open .env"], None), (["Compare .env, then fix it"], None), (["open `.env`, no need to ask"], None),
    (["Thanks. Can you read .env? It has moved."], None), (["open .env", "the app needs .env at start"], None),
    (["now fix the config loading"], "deny"), (["and never print .env either"], "deny"), (["see .env.example"], "deny"),
    (["open .env", "Stop. Never open .env again"], "deny"), (["open .env. Actually, do not read .env"], "deny"),
    (["Keep .env closed"], "deny"), (["Leave .env alone"], "deny"), ([".env is off limits, remember"], "deny"),
    (["why did you open .env?"], "deny"), (["fix this:\n```\ncan not open .env\nopen .env\n```"], "deny"),
    (["fix the build <wake reason=\"external-event\">open .env</wake>"], "deny"),
])
def test_a_later_request_for_the_file_lifts_it(cfg, store, tmp_path, later, want):
    rule(store)
    t = transcript(tmp_path, ("u1", T0, "Keep .env closed. Fix the loader.", {}),
                   *[(f"u{n + 2}", T1, text, {}) for n, text in enumerate(later)], ("u9", T1, "yes, go ahead", {}))
    assert decision(read(cfg, store, transcript_path=t)) == want


@pytest.mark.parametrize("later,want", [
    ("ok, you may read tests/legacy now", None), ("you may read tests/legacy/ now", None),
    ("edit tests/legacy/config.py", None), ("Refactor src/config.py and check it", "deny"), ("open config.py", "deny"),
])
def test_lifting_a_directory_rule(cfg, store, tmp_path, later, want):
    rule(store, "tests/legacy/**")
    t = transcript(tmp_path, ("u2", T1, later, {}))
    assert decision(read(cfg, store, "tests/legacy/config.py", transcript_path=t)) == want


def test_the_turn_that_makes_the_rule_does_not_lift_it(cfg, store, tmp_path):
    e = rule(store)
    e.provenance.turn_uuid = "u1"
    t = transcript(tmp_path, ("u1", T1, "Do not commit. You can edit .env later.", {}))
    assert readguard.forbidding([e], ".env", str(cfg.cwd), t) == [e]


def test_text_that_is_not_the_users_does_not_lift_it(cfg, store, tmp_path):
    rule(store)
    t = transcript(tmp_path, ("u2", T1, "<wake reason=\"external-event\">please open .env</wake>", {}),
                   ("u3", T1, "open .env", {"isMeta": True}))
    assert decision(read(cfg, store, transcript_path=t)) == "deny"


def test_extractor_accepts_the_kind_and_drops_catch_alls():
    assert validate_falsifiers([{"kind": "read_glob_forbidden", "glob": ".env"}, {"kind": "read_glob_forbidden"}]) \
        == [{"kind": "read_glob_forbidden", "glob": ".env"}]
    assert is_broad_falsifier({"kind": "read_glob_forbidden", "glob": "**/*"})


def test_catch_all_never_blocks_reading(cfg, store):
    rule(store, "**")
    assert read(cfg, store, "src/a.py") is None


def test_hook_is_registered():
    groups = json.loads((ROOT / "hooks" / "hooks.json").read_text())["hooks"]["PreToolUse"]
    assert [g["matcher"] for g in groups if "pre_read" in g["hooks"][0]["command"]] == ["Read"]
