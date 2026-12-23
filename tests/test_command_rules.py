"""Forbidden-command rules judge one command at a time and see the paths a command names (docs/RESEARCH-2026-12-23.md)."""
import re
import time

import pytest
from helpers import make_entry

from epistemic_monitor.bash_classifier import matches_one_act, split_segments
from epistemic_monitor.gate import GatePipeline, run_tier0

PUSH_MAIN = r"git\s+push\b.*\b(main|master)\b"   # what the live extractor writes for "never push directly to main"


def _trips(store, tmp_path, command):
    return [t.entry_id for t in run_tier0(store.active_entries(), "Bash", {"command": command}, str(tmp_path)).trips]


ALLOWED = [
    (PUSH_MAIN, "git push -u origin fix && gh pr create --base main"),
    (PUSH_MAIN, "git push origin fix; git checkout main"),
    (r"git\s+push\b[\s\S]*\bmain\b", "git push origin fix\ngit checkout main"),
    (r"git\s+push\b.*(--force|\s-f\b)", "git push origin x && rm -f /tmp/log"),
    (r"docker\s+compose\s+down\b[\s\S]*-v", "docker compose down && pytest -v"),
]
ALLOWED.append((PUSH_MAIN, "git push -u origin fix && gh pr create --base main --body \"$(cat <<'EOF'\nit's done\nEOF\n)\""))
ALLOWED.append((PUSH_MAIN, "git push origin fix 2>&1 | tail -3 && gh pr create --base main"))
DENIED = [
    (r"grep.*xargs git checkout main.*git merge", "grep -l x f | xargs git checkout main && git merge fix"),
    # a later command acts on what an earlier one set up (diff review 2026-12-23)
    (r"git\s+(checkout|switch)\s+main\b.*git\s+(commit|merge)", "git checkout main && git merge fix"),
    (r"use-context\s+prod.*kubectl\s+(apply|delete)", "kubectl config use-context prod && kubectl delete pod x"),
    (r"prod.*terraform.*apply", "for d in infra/prod; do terraform -chdir=$d apply; done"),
    (r"infra/prod.*terraform\s+apply", "if cd infra/prod; then terraform apply; fi"),
    (r"prod.*deploy", 'T="eu prod"; ./deploy $T'),
    (PUSH_MAIN, 'p() { git push origin "$1"; }; p main'),
    (PUSH_MAIN, 'p() { echo; git push origin "$1"; }; p main'),
    (r"rm\b.*package-lock\.json.*npm\s+(install|i)\b", "rm -rf node_modules package-lock.json && npm install"),
    (r"git\s+fetch.*\bmain\b.*git\s+(merge|rebase)", "git fetch origin main && git merge FETCH_HEAD"),
    (r"gh\s+pr\s+checkout.*git\s+push", "gh pr checkout 12 && git push --force"),
    (r"gh\s+pr\s+create.*gh\s+pr\s+merge", "gh pr create --fill && gh pr merge --squash"),
    (r"npm\s+run\s+build.*npm\s+publish", "npm run build && npm publish"),
    (r"DROP\s+TABLE.*psql", '(echo "DROP TABLE t;"; echo "COMMIT;") | psql'),
    (r"curl.*\bbash\b", "curl -o x.sh u && bash x.sh"),
    (r"git\s+commit\b.*--no-verify", "# don't\ngit commit -m 'fix; it' --no-verify # it's"),
    (PUSH_MAIN, "git push origin main"),
    (PUSH_MAIN, "git add -A && git commit -m x && git push origin main"),
    (PUSH_MAIN, 'bash -c "cd a && git push origin main"'),
    (PUSH_MAIN, "(cd a; git push origin main)"),
    (PUSH_MAIN, "git status || git push -u origin HEAD:main; echo done"),
    (r"git\s+commit\b.*--no-verify", 'git commit -m "a; b" --no-verify'),
    (r"curl.*\|\s*sh", "cd /tmp && curl x | sh"),
    (r"NODE_ENV=production.*deploy", "export NODE_ENV=production && npm run deploy"),
    (r"infra/prod.*terraform apply", "cd infra/prod && terraform init && terraform apply"),
    (r"T=prod.*deploy", "T=prod; ./deploy $T"),
    (r"git add.*&&.*git commit", "git add . && git commit -m x"),               # the pattern names the separator
    (r"git\s+push\b.*main", "git push origin 'x && echo main"),                 # unbalanced quote: judged whole
    (r"psql[\s\S]*DROP TABLE", "psql <<EOF\nselect 1;\nDROP TABLE t;\nEOF"),    # heredoc: judged whole
    (r"rm\b.*build", "rm -rf $(echo a; echo build)"),                           # substitution: judged whole
]


@pytest.mark.parametrize("pattern,command", ALLOWED)
def test_a_pattern_does_not_span_two_commands(store, tmp_path, pattern, command):
    make_entry(store, type="constraint", falsifiers=[{"kind": "command_regex_forbidden", "pattern": pattern}])
    assert re.search(pattern, command)   # the old check denied it
    assert _trips(store, tmp_path, command) == []


@pytest.mark.parametrize("pattern,command", DENIED)
def test_violations_still_trip(store, tmp_path, pattern, command):
    e = make_entry(store, type="constraint", falsifiers=[{"kind": "command_regex_forbidden", "pattern": pattern}])
    assert _trips(store, tmp_path, command) == [e.id]


def test_narrowing_never_adds_a_match():
    cases = ALLOWED + DENIED
    for p, _ in cases:
        for _, c in cases:
            assert not matches_one_act(p, c) or re.search(p, c)


def test_split_segments_respects_quotes_and_escapes():
    parts = lambda c: [s.strip() for s, _ in split_segments(c)]  # noqa: E731
    assert parts("a 'x && y' && b \"c;d\" | e || f") == ["a 'x && y'", 'b "c;d" | e', "f"]
    assert parts(r"find . -exec rm {} \; && b") == [r"find . -exec rm {} \;", "b"]
    assert parts("a && b $(c; d) && e") == ["a", "b $(c; d) && e"]
    assert split_segments("echo 'open") is None
    for c in ("a; b\nc && d || e", "x"):
        assert "".join(s + sep for s, sep in split_segments(c)) == c


@pytest.mark.parametrize("command", [
    'URL="https://a.example/x?' + "&".join(f"k{i}=v{i}" for i in range(60)) + '" curl -s x; git push origin main',
    "cd a\n" * 2000 + "cd a; git push origin main", "echo x; " * 40 + "git push origin main",
    "A=b " * 5000 + "; git push origin main", "git push origin " + "x" * 100_000 + " main",
])
def test_long_commands_are_judged_quickly(store, tmp_path, command):
    make_entry(store, type="constraint", scope={"paths": ["a/**"]}, falsifiers=[{"kind": "command_regex_forbidden", "pattern": PUSH_MAIN}])
    e = make_entry(store, type="constraint", statement="Never push to main.", falsifiers=[{"kind": "command_regex_forbidden", "pattern": PUSH_MAIN}])
    t0 = time.monotonic()
    assert e.id in _trips(store, tmp_path, command)
    assert time.monotonic() - t0 < 2


def test_narrowed_out_rule_is_still_a_candidate_and_spends_no_budget(cfg, store):
    e = make_entry(store, type="constraint", statement="Never push directly to main.",
                   falsifiers=[{"kind": "command_regex_forbidden", "pattern": PUSH_MAIN}])
    pipe = GatePipeline(store, cfg)
    for _ in range(6):
        r = pipe.evaluate("Bash", {"command": "git push -u origin fix && gh pr create --base main"}, "s", [])
        assert r.decision == "allow" and e.id in r.candidates
    assert pipe.evaluate("Bash", {"command": "git push origin main"}, "s", []).decision == "deny"


ENV = {"scope": {"paths": ["**/.env"]}, "falsifiers": [{"kind": "command_regex_forbidden", "pattern": r"git\s+(add|commit)\b.*\.env"}]}


@pytest.mark.parametrize("command,trips", [
    ("git add .env", True), ("git add -f ./.env && git commit -m x", True), ("git add src/.env", True),
    ("git add .env.example", False), ("cd src && git add .env", True),
    ("git add .env && git commit -m \"$(cat <<'EOF'\nx\nEOF\n)\"", True),
    ('git commit -m "ignore config/.env"', False), ("cat > n.md <<'EOF'\nnever run git add .env here\nEOF", False),
    ('git commit -m "x" # not .env', False), ('git commit -m "config/.env"', False), ("git add . ':!config/.env'", False), ("git add src/a.py", False), ("cat .env", False),
    ("cat .env && git add docs/dotenv.env.md", False),   # the command that matches is not the one that names the path
])
def test_path_scoped_command_rule_sees_the_paths_a_command_names(store, tmp_path, command, trips):
    e = make_entry(store, type="constraint", statement="Never commit .env files.", **ENV)
    assert _trips(store, tmp_path, command) == ([e.id] if trips else [])


def test_absolute_path_and_directory_scope(store, tmp_path):
    e = make_entry(store, type="constraint", statement="Never use npm in web/.", scope={"paths": ["web/**"]},
                   falsifiers=[{"kind": "command_regex_forbidden", "pattern": r"\bnpm\s+(install|--prefix)"}])
    assert _trips(store, tmp_path, "cd web && npm install") == [e.id]
    assert _trips(store, tmp_path, f"npm --prefix={tmp_path}/web install") == [e.id]
    assert _trips(store, tmp_path, f"npm --prefix {tmp_path}/web install") == [e.id]
    assert _trips(store, tmp_path, "npm install") == []          # outside the scope
    assert _trips(store, tmp_path, "cd ./web && npm install") == [e.id]
    for c in ("cd api && npm install", "cd web && npm run build && cd .. && npm install", "(cd web && ls) && npm install",
              'grep -rn "npm install" web/', "cd web && npm run build && cd - && npm install",
              'cd web && ls; cd "$ROOT" && npm install', "cd web && ls; cd && npm install",
              "cd web && ls && (cd ../api && npm install)"):
        assert _trips(store, tmp_path, c) == [], c


def test_a_malformed_pattern_does_not_raise(store, tmp_path):
    make_entry(store, type="constraint", scope={"paths": ["web/**"]}, falsifiers=[{"kind": "command_regex_forbidden", "pattern": None}])
    r = run_tier0(store.active_entries(), "Bash", {"command": "ls web"}, str(tmp_path))
    assert [t.kind for t in r.trips if t.kind != "falsifier_error"] == []


def test_agent_rule_gains_no_reach(store, tmp_path):
    make_entry(store, type="constraint", source="agent", confirmed=False, **ENV)
    assert _trips(store, tmp_path, "git add .env") == []


def test_scope_tools_still_exclude_bash(store, tmp_path):
    make_entry(store, type="constraint", scope={"paths": ["**/.env"], "tools": ["Write"]}, falsifiers=ENV["falsifiers"])
    assert _trips(store, tmp_path, "git add .env") == []


def test_a_costly_pattern_stays_inside_the_hook_timeout(store, tmp_path):
    e = make_entry(store, type="constraint", falsifiers=[{"kind": "command_regex_forbidden", "pattern": r"git\b.*push\b.*\bmain\b"}])
    for n in (270, 1500):   # just under the split cap, and far over it
        t0 = time.monotonic()
        assert _trips(store, tmp_path, "echo '" + "git push fix " * n + "'; git push origin main") == [e.id]
        assert _trips(store, tmp_path, "x; " * 20 + "echo '" + "git push fix " * (n - 10) + "$a'; git push origin main") == [e.id]
        assert time.monotonic() - t0 < 5
