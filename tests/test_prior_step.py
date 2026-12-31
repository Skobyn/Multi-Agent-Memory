import time

import pytest

from helpers import make_entry

from epistemic_monitor.gate import run_tier0
from epistemic_monitor.prior_step import prior_in_command

RULE = {"kind": "command_requires_prior", "pattern": r"git commit", "prior_pattern": r"pytest", "window": 20}
HEREDOC = "git commit -m \"$(cat <<'EOF'\nFix it; really && truly\n\nCo-Authored-By: x\nEOF\n)\""

MET = [
    "pytest -q && git commit -m x",
    "git add -A && pytest && git commit -m x && git push",
    "cd x && python3 -m pytest -q 2>&1 && git add -A && " + HEREDOC,
    "pytest &> out.txt && git commit -m x".replace("&> out.txt", "&> /dev/null"),
    "pytest && git commit -m 'one; two && three\nfour'",
    "pytest &&\ngit commit -m x",
    "pytest \\\n  && git commit -m x",
    "# run the tests\npytest && git commit -m x",
    "PYTHONPATH=src .venv/bin/pytest && git commit -m x",
    "timeout 60 uv run pytest -k 'a|b' && git commit -m x",
    "git status; pytest && git commit -m x",
    "pytest && " + HEREDOC + " && git log -1",
    "pytest && git commit -m a && git commit --amend --no-edit",
    "pytest && git commit -m x && echo $(git rev-parse HEAD)",
    "pytest --version && git commit -m x",   # accepted: the history check takes it too
]
NOT_MET = [
    "git commit -m x",
    "pytest; git commit -m x", "pytest\ngit commit -m x", "pytest || git commit -m x", "pytest & git commit -m x",
    "pytest | tail -5 && git commit -m x",
    "true || pytest && git commit -m x",
    "! pytest && git commit -m x",
    "git commit -m x && pytest", HEREDOC + " && pytest",
    'git commit -m "pytest && git commit"',
    "git commit -m a && pytest && git commit -m b", "ls; git commit -m a && pytest && git commit -m b",
    "echo pytest && git commit -m x", "echo 'pytest' && git commit -m x", "# pytest\ngit commit -m x",
    "# pytest && true\ngit commit -m x",
    "pip install pytest && git commit -m x", "git add tests/pytest.ini && git commit -m x",
    "pytest && sed -i s/a/b/ src/a.py && git commit -m x", "pytest && echo x > src/a.py && git commit -m x",
    "pytest && git commit -m a && sed -i s/a/b/ src/a.py && git commit -m b",
    "pytest && echo 'then git commit'; sed -i s/a/b/ src/a.py; git commit -m b",
    "pytest && " + HEREDOC + "; git commit -m b", "pytest && git commit -m a && x=$(date); git commit -m b",
    "pytest && python fix.py && git commit -am x", "pytest && npm run format && git commit -am x",
    "pytest && git pull && git commit -m x", "pytest && git checkout other && git commit -m x",
    "RUNNER=pytest make build && git commit -m x", "tests/pytest/setup.sh && git commit -m x",
    "(cd x && pytest) && git commit -m x",   # accepted false deny: subshells are not followed
    "echo 'pytest && git commit -m x",
    "echo $(pytest && git commit -m x)",
]


@pytest.mark.parametrize("command", MET)
def test_step_in_the_same_chain_clears_the_rule(store, cfg, command):
    e = make_entry(store, type="process", statement="Run pytest before every commit.", falsifiers=[dict(RULE)])
    r = run_tier0([e], "Bash", {"command": command}, str(cfg.cwd), [])
    assert not r.trips and r.cleared == [e.id]


@pytest.mark.parametrize("command", NOT_MET)
def test_anything_else_is_judged_as_before(store, cfg, command):
    e = make_entry(store, type="process", statement="Run pytest before every commit.", falsifiers=[dict(RULE)])
    r = run_tier0([e], "Bash", {"command": command}, str(cfg.cwd), [])
    assert [t.kind for t in r.trips] == ["command_requires_prior"] and not r.cleared


def test_history_still_satisfies_the_rule(store, cfg):
    e = make_entry(store, type="process", statement="Run pytest before every commit.", falsifiers=[dict(RULE)])
    r = run_tier0([e], "Bash", {"command": "git commit -m x"}, str(cfg.cwd), [{"tool": "Bash", "command": "pytest"}])
    assert not r.trips and r.cleared == [e.id]


def test_commit_and_push_rule_with_a_heredoc_message():
    f = {"pattern": r"git (commit|push)", "prior_pattern": r"pytest"}
    assert prior_in_command(f, "pytest && " + HEREDOC + " && git push")
    assert not prior_in_command(f, "pytest && " + HEREDOC + "; git push")


@pytest.mark.parametrize("prior", [r".*pytest", r"(^|.*\s)pytest", r".*\bpytest\b.*", r"^pytest", r"\bpytest\b", r"(pytest|npm test)",
                                   r"python3? -m pytest|pytest"])
def test_loose_prior_patterns(prior):
    f = {"pattern": "git commit", "prior_pattern": prior}
    assert prior_in_command(f, "pytest -q && git commit -m x")
    assert prior_in_command(f, "python3 -m pytest && git commit -m x")
    assert not prior_in_command(f, "pip install pytest && git commit -m x")
    assert not prior_in_command(f, "echo pytest && git commit -m x")


def test_variable_value_is_not_the_step():
    f = {"pattern": "git commit", "prior_pattern": "test"}
    assert not prior_in_command(f, "NODE_ENV=test npm run build && git commit -m x")
    assert prior_in_command({**f, "prior_pattern": "npm (run )?test"}, "npm test && git commit -m x")


def test_push_rule_is_not_met_by_a_commit_message_about_pytest():
    f = {"pattern": r"git push", "prior_pattern": r"pytest"}
    assert not prior_in_command(f, "git commit -m 'fix pytest config' && git push")


def test_pattern_spanning_two_commands_is_judged_as_before():
    f = {"pattern": r"git commit.*push", "prior_pattern": r"pytest"}
    assert not prior_in_command(f, "pytest && git commit -m x && git push")


def test_long_commands_are_fast():
    t = time.monotonic()
    for n in (1000, 100_000):
        prior_in_command(RULE, "python -m " * n + "&& git commit")
        prior_in_command(RULE, "a=b " * n + "&& git commit")
        prior_in_command(RULE, "git commit $(cat <<'E'\n" * (n // 20))
    assert time.monotonic() - t < 1
