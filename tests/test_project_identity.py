"""The ledger follows the session's project, whatever directory a call runs in (docs/RESEARCH-2026-12-24.md)."""
import io
import json
import os
import subprocess
import sys

import pytest

from epistemic_monitor import coverage, doctor, hooklib
from epistemic_monitor.config import load_config
from epistemic_monitor.gate import change_from_tool_input, run_tier0
from epistemic_monitor.hooks import HANDLERS
from epistemic_monitor.project import command_dir, glob_path, project_root, tree_root
from epistemic_monitor.store import LedgerStore
from helpers import ROOT, make_entry


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with a nested worktree (what an isolated subagent gets) and a sibling one."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    for name in ("EPISTEMIC_DATA_DIR", "EPISTEMIC_PROJECT_DIR", "CLAUDE_ENV_FILE", "CLAUDE_PROJECT_DIR"):
        monkeypatch.delenv(name, raising=False)
    for role in ("DECISION_MODEL", "ADVISOR", "EXTRACTOR", "EMBEDDINGS"):
        monkeypatch.setenv(f"EPISTEMIC_{role}_PROVIDER", "none")
    root = tmp_path.resolve() / "app"
    for rel in ("src/a.py", "packages/api/a.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x = 1\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    git(root, "worktree", "add", "-q", ".claude/worktrees/agent-1", "-b", "agent-1")
    git(root, "worktree", "add", "-q", "../app-feature", "-b", "feature")
    return root


def rule(root, kind="path_glob_forbidden", **fields):
    store = LedgerStore(load_config(root))
    e = make_entry(store, type="constraint", statement="A user rule.", falsifiers=[{"kind": kind, **fields}])
    store.close()
    return e


def decide(monkeypatch, root, cwd, tool, tool_input, session="s1"):
    """PreToolUse as Claude Code runs it: CLAUDE_PROJECT_DIR stays, the payload's cwd moves."""
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    out = io.StringIO()
    hooklib.run("pre_tool_use", HANDLERS["pre_tool_use"], stdout=out, payload={
        "session_id": session, "cwd": str(cwd), "tool_name": tool, "tool_input": tool_input, "tool_use_id": "t"})
    return "deny" if '"permissionDecision": "deny"' in out.getvalue() else "allow"


def edit(path):
    return {"file_path": str(path), "old_string": "x", "new_string": "y"}


# ---------------------------------------------------------------- the hole
def test_rule_survives_cd(repo, monkeypatch):
    rule(repo, glob="packages/api/a.py")
    sub = repo / "packages/api"
    assert decide(monkeypatch, repo, sub, "Edit", edit(sub / "a.py")) == "deny"
    assert decide(monkeypatch, repo, sub, "Bash", {"command": "echo y > a.py"}) == "deny"


def test_bash_path_is_read_from_the_directory_it_runs_in(repo, monkeypatch):
    rule(repo, glob="src/a.py")
    assert decide(monkeypatch, repo, repo / "packages/api", "Bash", {"command": "echo y > src/a.py"}) == "allow"
    assert decide(monkeypatch, repo, repo / "packages/api", "Bash", {"command": "echo y > ../../src/a.py"}) == "deny"


@pytest.mark.parametrize("tree", [".claude/worktrees/agent-1", "../app-feature"])
def test_rule_holds_in_a_worktree(repo, monkeypatch, tree):
    rule(repo, glob="src/a.py")
    wt = (repo / tree).resolve()
    assert decide(monkeypatch, repo, wt, "Edit", edit(wt / "src/a.py")) == "deny"
    assert decide(monkeypatch, repo, wt / "src", "Bash", {"command": "echo y > a.py"}) == "deny"


def test_worktree_location_is_not_a_project_path(repo, monkeypatch):
    rule(repo, glob=".claude/*")
    wt = repo / ".claude/worktrees/agent-1"
    assert decide(monkeypatch, repo, wt, "Edit", edit(wt / "src/a.py")) == "allow"
    assert decide(monkeypatch, repo, repo, "Edit", edit(repo / ".claude/settings.json")) == "deny"


def test_companion_file_is_looked_up_in_the_worktree(repo, monkeypatch):
    rule(repo, kind="path_glob_required_with", glob="src/*.py", requires="tests/test_{stem}.py")
    wt = repo / ".claude/worktrees/agent-1"
    write = {"file_path": str(wt / "src/new.py"), "content": "x"}
    assert decide(monkeypatch, repo, wt, "Write", write) == "deny"
    (wt / "tests").mkdir()
    (wt / "tests/test_new.py").write_text("")
    assert decide(monkeypatch, repo, wt, "Write", write) == "allow"
    assert decide(monkeypatch, repo, repo, "Write", write) == "allow"   # the file decides, not the caller's directory


def test_a_step_run_in_one_worktree_does_not_count_in_another(repo, monkeypatch):
    rule(repo, kind="command_requires_prior", pattern=r"git\s+commit", prior_pattern="pytest")
    wt = repo / ".claude/worktrees/agent-1"
    commit = {"command": "git commit -m x"}
    assert decide(monkeypatch, repo, wt, "Bash", {"command": "pytest -q"}) == "allow"
    assert decide(monkeypatch, repo, repo, "Bash", commit) == "deny"
    assert decide(monkeypatch, repo, wt, "Bash", commit) == "allow"


def test_absolute_bash_path_is_a_project_path():
    # not under /tmp, which the classifier never treats as source
    assert change_from_tool_input("Bash", {"command": "rm /srv/app/src/a.py"}, "/srv/app", "/srv/app/docs").targets == ["src/a.py"]


# ---------------------------------------------------------------- one repository, one ledger
def test_session_started_in_a_worktree_uses_the_main_ledger(repo, monkeypatch):
    rule(repo, glob="src/a.py")
    wt = (repo / "../app-feature").resolve()
    assert load_config(wt).data_dir == load_config(repo).data_dir
    assert decide(monkeypatch, wt, wt, "Edit", edit(wt / "src/a.py")) == "deny"


def test_subdirectory_session_keeps_its_own_ledger(repo, monkeypatch):
    sub = repo / "packages/api"
    assert load_config(sub).data_dir != load_config(repo).data_dir
    rule(sub, glob="a.py")
    assert decide(monkeypatch, sub, sub, "Edit", edit(sub / "a.py")) == "deny"
    wt = repo / ".claude/worktrees/agent-1"
    assert load_config(wt / "packages/api").cwd == sub
    assert decide(monkeypatch, sub, wt, "Edit", edit(wt / "packages/api/a.py")) == "deny"


def test_missing_project_dir_falls_back_to_the_payload(repo, monkeypatch):
    rule(repo, glob="src/a.py")
    out = io.StringIO()
    hooklib.run("pre_tool_use", HANDLERS["pre_tool_use"], stdout=out, payload={
        "session_id": "s", "cwd": str(repo), "tool_name": "Edit", "tool_input": edit(repo / "src/a.py")})
    assert '"deny"' in out.getvalue()


def test_cli_finds_the_ledger_after_cd(repo, tmp_path, monkeypatch):
    rule(repo, glob="src/a.py")
    env_file = tmp_path / "env.sh"
    monkeypatch.setenv("CLAUDE_ENV_FILE", str(env_file))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    for source in ("startup", "compact"):
        hooklib.run("session_start", HANDLERS["session_start"], stdout=io.StringIO(),
                    payload={"session_id": "s", "cwd": str(repo), "source": source})
    assert env_file.read_text().count("EPISTEMIC_PROJECT_DIR") == 1
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "CLAUDE_ENV_FILE")}
    r = subprocess.run(["bash", "-c", f'. "{env_file}" && "{sys.executable}" -I "{ROOT}/bin/em-hook" ledger list'],
                       cwd=repo / "packages/api", env=env, capture_output=True, text=True)
    assert "C-0001" in r.stdout, r.stderr


# ---------------------------------------------------------------- worktree detection
def test_worktree_detection(repo, tmp_path):
    wt = repo / ".claude/worktrees/agent-1"
    assert project_root(wt) == str(repo) and project_root(wt / "src") == str(repo / "src")
    assert project_root(repo / "src") == str(repo / "src") and project_root(tmp_path) == str(tmp_path)
    assert glob_path(str(wt / "src/not-there-yet.py"), repo, repo) == "src/not-there-yet.py"
    assert tree_root(wt / "src", repo) == str(wt)
    # a planted .git file that points at the repository, without git's own back-reference
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / ".git").write_text((wt / ".git").read_text())
    assert project_root(fake) == str(fake) and tree_root(fake, repo) == str(repo)


def test_worktree_with_relative_links(repo):
    wt = repo / ".claude/worktrees/agent-1"
    gitdir = repo / ".git/worktrees/agent-1"
    (wt / ".git").write_text("gitdir: " + os.path.relpath(gitdir, wt) + "\n")
    (gitdir / "gitdir").write_text(os.path.relpath(wt / ".git", gitdir) + "\n")
    assert project_root(wt) == str(repo) and tree_root(wt, repo) == str(wt)


@pytest.mark.parametrize("name, content", [("commondir", None), ("commondir", b"\xff\xfe"), (".git", b"gitdir: \0x")])
def test_broken_git_metadata_neither_hangs_nor_raises(repo, name, content):
    wt = repo / ".claude/worktrees/agent-1"
    target = wt / ".git" if name == ".git" else repo / ".git/worktrees/agent-1" / name
    target.unlink()
    os.mkfifo(target) if content is None else target.write_bytes(content)
    assert project_root(wt) == str(wt)
    assert glob_path(str(wt / "a.py"), repo, repo).startswith(".claude/worktrees")


def test_glob_path_forms(tmp_path):
    root = tmp_path.resolve() / "p"
    (root / "src").mkdir(parents=True)
    link = root.parent / "link"
    link.symlink_to(root)
    assert glob_path("src/", root, root) == "src/"
    assert glob_path("./src/a.py", root, root) == "src/a.py"
    assert glob_path(str(link / "src/a.py"), root, root) == "src/a.py"
    assert glob_path("../q/a.py", root, root) == "../q/a.py"
    assert glob_path("$DIR/a.py", root, root / "src") == "$DIR/a.py"
    assert glob_path("", root, root) == ""


def test_absolute_and_trailing_slash_globs_still_match_bash(store, tmp_path):
    root = str(store.config.cwd)
    make_entry(store, type="constraint", statement="Leave the hosts file alone.",
               falsifiers=[{"kind": "path_glob_forbidden", "glob": "/etc/**"}])
    make_entry(store, type="constraint", statement="Keep src.", falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/**"}])
    ids = lambda cmd: {t.entry_id for t in run_tier0(store.active_entries(), "Bash", {"command": cmd}, root).trips}
    assert ids("echo x > /etc/hosts") == {"C-0001"}
    assert ids("rm -r src/") == {"C-0002"}
    assert change_from_tool_input("Edit", edit("/etc/hosts"), root).path.endswith("/etc/hosts")


# ---------------------------------------------------------------- review of the finished diff
def trips(monkeypatch, root, cwd, glob, path, tool="Edit"):
    rule(root, glob=glob)
    return decide(monkeypatch, root, cwd, tool, edit(path) if tool == "Edit" else {"command": path})


def test_a_worktree_of_another_repository_is_not_mapped(repo, tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    lib.mkdir()
    git(lib, "init", "-q")
    git(lib, "commit", "-q", "--allow-empty", "-m", "x")
    git(lib, "worktree", "add", "-q", str(repo / "vendor/lib"), "-b", "v")
    assert trips(monkeypatch, repo, repo, "vendor/**", repo / "vendor/lib/a.c") == "deny"


def test_a_plain_folder_of_checkouts(repo, monkeypatch):
    outer = repo.parent
    assert trips(monkeypatch, outer, outer, "app-feature/**", outer / "app-feature/src/a.py") == "deny"
    assert decide(monkeypatch, outer, outer, "Edit", edit(outer / "app/src/a.py")) == "allow"


def test_a_rule_can_name_one_checkout(repo, monkeypatch):
    feature = repo.parent / "app-feature"
    assert trips(monkeypatch, repo, repo, "../app-feature/**", feature / "src/a.py") == "deny"
    rule(repo, glob=f"{repo}/packages/**")
    assert decide(monkeypatch, repo, feature, "Edit", edit(repo / "packages/api/a.py")) == "deny"


def test_an_absolute_rule_on_the_main_checkout_leaves_worktrees_alone(repo, monkeypatch):
    feature = repo.parent / "app-feature"
    assert trips(monkeypatch, repo, feature, f"{repo}/src/**", feature / "src/a.py") == "allow"


def test_nested_repository_inside_a_worktree(repo, monkeypatch):
    wt = repo / ".claude/worktrees/agent-1"
    (wt / "libs/sub").mkdir(parents=True)
    git(wt / "libs/sub", "init", "-q")
    assert trips(monkeypatch, repo, wt, "libs/sub/**", wt / "libs/sub/a.py") == "deny"
    assert tree_root(wt / "libs/sub", repo) == str(wt)


def test_ledger_survives_removal_of_the_sessions_worktree(repo, monkeypatch):
    rule(repo, glob="deploy/**")
    feature = repo.parent / "app-feature"
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(feature))
    hooklib.run("session_start", HANDLERS["session_start"], stdout=io.StringIO(),
                payload={"session_id": "s", "cwd": str(feature), "source": "startup"})
    git(repo, "worktree", "remove", "--force", str(feature))
    assert decide(monkeypatch, feature, repo, "Edit", edit(repo / "deploy/x")) == "deny"
    feature.mkdir()   # something recreated the directory
    assert load_config(feature).cwd == repo
    git(feature, "init", "-q")
    assert load_config(feature).cwd == feature


@pytest.mark.parametrize("cwd, command", [("", "cp x.py src/."), ("", "rm -rf src/."), ("src", "cp ../x.py ."),
                                          ("", "cd src && cp ../x.py ./"), ("", "cd src && echo y > a.py")])
def test_directory_operands_and_leading_cd(repo, monkeypatch, cwd, command):
    assert trips(monkeypatch, repo, repo / cwd, "src/**", command, "Bash") == "deny"


def test_command_dir():
    assert command_dir("cd ../wt && pytest", "/a/b") == "/a/wt"
    assert command_dir("cd 'x y' && ls", "/a") == "/a/x y"
    for cmd in ("cd $D && ls", "cd x && cd y && ls", "echo cd x && ls", "cd - && ls", "cd x || ls", "ls"):
        assert command_dir(cmd, "/a") == "/a"


def test_step_run_through_cd_counts_in_that_worktree(repo, monkeypatch):
    rule(repo, kind="command_requires_prior", pattern=r"git\s+commit", prior_pattern="pytest")
    feature = repo.parent / "app-feature"
    decide(monkeypatch, repo, repo, "Bash", {"command": f"cd {feature} && pytest -q"})
    assert decide(monkeypatch, repo, feature, "Bash", {"command": "git commit -m x"}) == "allow"


def test_directory_operands_outside_the_project(repo, monkeypatch):
    rule(repo, glob="../shared/**")
    rule(repo, glob="/etc/nginx/**")
    for cmd in ("rm -rf ../shared/", "cp x ../shared/.", "cp x /etc/nginx/"):
        assert decide(monkeypatch, repo, repo, "Bash", {"command": cmd}, session=cmd) == "deny", cmd


def test_sibling_rule_of_a_subdirectory_session_in_a_worktree(repo, monkeypatch):
    sub = repo.parent / "app-feature/packages/api"
    assert trips(monkeypatch, sub, sub, "../web/**", sub.parent / "web/a.js") == "deny"


def test_failed_cd_does_not_move_the_command(repo, monkeypatch):
    assert trips(monkeypatch, repo, repo, "src/a.py", "cd nosuch; echo y > src/a.py", "Bash") == "deny"


@pytest.mark.skipif(sys.platform == "darwin", reason="APFS refuses names that are not UTF-8")
def test_worktree_with_a_name_that_is_not_utf8(repo, monkeypatch):
    wt = os.fsdecode(os.fsencode(repo.parent) + b"/wt-\xff")
    git(repo, "worktree", "add", "-q", wt, "-b", "odd")
    assert trips(monkeypatch, repo, wt, "src/**", wt + "/src/a.py") == "deny"


def test_unplaceable_and_machine_wide_globs(repo, monkeypatch):
    rule(repo, glob="/**")
    assert trips(monkeypatch, repo, repo, f"{repo}/**", "echo x > $LOG", "Bash") == "allow"
    store = LedgerStore(load_config(repo))
    store.supersede("C-0002", None, "x", by="user")
    store.close()
    assert decide(monkeypatch, repo, repo, "Edit", edit(repo / "src/a.py")) == "allow"


def test_env_file_without_a_final_newline(repo, tmp_path, monkeypatch):
    env_file = tmp_path / "env.sh"
    env_file.write_text("export FOO=1")
    monkeypatch.setenv("CLAUDE_ENV_FILE", str(env_file))
    hooklib.run("session_start", HANDLERS["session_start"], stdout=io.StringIO(),
                payload={"session_id": "s", "cwd": str(repo), "source": "startup"})
    assert env_file.read_text().splitlines()[0] == "export FOO=1"


def test_rules_left_in_an_old_worktree_ledger_are_announced_once(repo, monkeypatch):
    feature = repo.parent / "app-feature"
    cfg = load_config(repo)
    old = cfg.data_dir.parent.parent / str(feature).replace("/", "-").replace("_", "-") / "epistemic"
    old.mkdir(parents=True)
    rule(repo, glob="x")
    (old / "ledger.jsonl").write_text(cfg.ledger_path.read_text())
    said = []
    for _ in range(2):
        out = io.StringIO()
        hooklib.run("session_start", HANDLERS["session_start"], stdout=out,
                    payload={"session_id": "s", "cwd": str(repo), "source": "startup"})
        said.append("sit in ledgers filed under" in json.loads(out.getvalue()).get("systemMessage", ""))
    assert said == [True, False]


def test_relative_data_dir_does_not_follow_the_shell(repo, monkeypatch):
    monkeypatch.setenv("EPISTEMIC_DATA_DIR", ".em")
    assert load_config(repo).data_dir == repo / ".em"


# ---------------------------------------------------------------- around it
def test_doctor_lists_stray_ledgers(repo):
    rule(repo / "packages/api", glob="a.py")
    rule(repo.parent / "app-mobile", glob="a.py")   # a project of its own, whose slug looks the same
    assert len(doctor.stray_ledgers(load_config(repo))) == 2
    assert [p.split("/")[-2][-12:] for p, _ in doctor.stray_ledgers(load_config(repo), certain=True)] == ["packages-api"]


def test_coverage_uses_the_last_sessions_transcript(repo, tmp_path):
    cfg = load_config(repo)
    cfg.ensure_dirs()
    t = tmp_path / "t.jsonl"
    t.write_text("")
    (cfg.data_dir / "status.json").write_text(json.dumps({"transcript_path": str(t)}))
    assert coverage.coverage_for(cfg)["transcript"] == str(t)


def test_parallel_writers_get_distinct_ids(repo):
    code = ("import sys; sys.path[:0] = [sys.argv[1] + '/src', sys.argv[1] + '/tests']\n"
            "from epistemic_monitor.config import load_config\nfrom epistemic_monitor.store import LedgerStore\n"
            "from helpers import make_entry\ns = LedgerStore(load_config(sys.argv[2]))\n"
            "for i in range(25): make_entry(s, type='constraint', statement=f'{sys.argv[3]} {i}')\n")
    load_config(repo).ensure_dirs()
    LedgerStore(load_config(repo)).close()
    procs = [subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(repo), str(k)]) for k in range(4)]
    assert [p.wait(60) for p in procs] == [0] * 4
    s = LedgerStore(load_config(repo))
    assert len(s.active_entries()) == 100
    s.close()
