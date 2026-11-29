"""Every path a Bash command writes, deletes or moves reaches the path falsifiers (docs/RESEARCH-2026-11-29.md)."""
import time

import pytest
from helpers import make_entry

from epistemic_monitor.bash_classifier import classify
from epistemic_monitor.gate import run_tier0


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/auth.py").write_text("x")
    (tmp_path / "src/x.py").write_text("x")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("x")
    (tmp_path / "build").mkdir()
    return tmp_path


def _auth(store, scoped=False):
    kw = {"scope": {"paths": ["src/auth.py"]}} if scoped else {}
    return make_entry(store, type="constraint", statement="Never touch src/auth.py.",
                      falsifiers=[{"kind": "path_glob_forbidden", "glob": "src/auth.py"}], **kw)


def _trips(store, repo, cmd):
    return [t.kind for t in run_tier0(store.active_entries(), "Bash", {"command": cmd}, str(repo)).trips]


DENY = [
    "mv src/auth.py src/old_auth.py", "git mv src/auth.py x", "rm -f a.py src/auth.py", "rm -rf node_modules src/auth.py",
    "rm -- src/auth.py", "rm 'src/auth.py'", 'rm "src/auth.py"', "rm ./src/auth.py", "rm {cwd}/src/auth.py",
    "echo x > {cwd}/src/auth.py", "sed -i s/a/b/ src/auth.py", "sed -i.bak -e s/a/b/ src/auth.py",
    "perl -pi -e 's/a/b/' src/auth.py", "rm src/*.py", "rm src/auth.p?", "rm src/{auth,x}.py", "mv src/auth.py{,.bak}",
    "rm -r src", "rm -rf .", "mv src lib", "mv -t lib src/auth.py", "git rm -r src",
    "python3 -c \"open('src/auth.py','w').write('x')\"",
    "python3 - <<'EOF'\nwith open('src/auth.py', 'w') as f:\n    f.write('x')\nEOF",
    "python3 -c \"from pathlib import Path; Path('src/auth.py').write_text('x')\"",
    "python3 -c \"import os; os.remove('src/auth.py')\"",
    "node -e \"require('fs').writeFileSync('src/auth.py', 'x')\"",
    "FOO=1 sudo rm src/auth.py", "cd /tmp && rm -f {cwd}/src/auth.py",
]
ALLOW = [
    "cp src/auth.py /tmp/x", "rm -rf build dist", "mv node_modules/a node_modules/b", "rm -r docs", "cat src/auth.py",
    "git rm --cached src/auth.py", "grep -rn \"open('src/auth.py','w')\" src", "rm src/zzz*.py",
    'git commit -m "$(cat <<EOF\nrm src/auth.py was considered\nEOF\n)"', "python3 -c \"open('src/auth.py').read()\"",
]


@pytest.mark.parametrize("cmd", DENY)
def test_trips(store, repo, cmd):
    _auth(store)
    assert _trips(store, repo, cmd.replace("{cwd}", str(repo))) == ["path_glob_forbidden"], cmd


@pytest.mark.parametrize("cmd", ALLOW)
def test_does_not_trip(store, repo, cmd):
    _auth(store)
    assert _trips(store, repo, cmd.replace("{cwd}", str(repo))) == [], cmd


@pytest.mark.parametrize("cmd", ["rm -r src", "mv src/auth.py x", "rm {cwd}/src/auth.py"])
def test_path_scoped_entry_is_in_scope(store, repo, cmd):
    e = _auth(store, scoped=True)
    r = run_tier0(store.active_entries(), "Bash", {"command": cmd.replace("{cwd}", str(repo))}, str(repo))
    assert e.id in r.scoped_entries and r.trips


def test_classifier_reports_every_operand():
    c = classify("rm -f a.py src/auth.py")
    assert c.paths == ["a.py", "src/auth.py"] and c.removed == ["a.py", "src/auth.py"]
    c = classify("mv -t lib src/auth.py")
    assert c.removed == ["src/auth.py"]
    assert classify("rm -rf node_modules/.cache").verdict == "no_source_write"
    assert classify("tee -a src/c.yaml <<< 'db: mongo'").paths == ["src/c.yaml"]


def test_unbalanced_quotes_and_huge_input_do_not_raise(store, repo):
    _auth(store)
    assert _trips(store, repo, "rm 'src/auth.py") is not None
    t = time.perf_counter()
    run_tier0(store.active_entries(), "Bash", {"command": "rm " + " ".join(f"f{i}.py" for i in range(5000))}, str(repo))
    run_tier0(store.active_entries(), "Bash", {"command": "rm " + "{a,b}" * 40}, str(repo))
    assert time.perf_counter() - t < 1.0


def test_documented_miss_obfuscated_path(store, repo):
    """A path built at run time is not seen at Tier 0 (a PostToolUse fingerprint is the specified fix)."""
    _auth(store)
    assert _trips(store, repo, "python3 -c \"open('src/'+'auth.py','w')\"") == []


# ---- second round: review of the finished diff
ROUND2_DENY = [
    "cat <<'EOF' | bash\nrm src/auth.py\nEOF", "cat <<'EOF' | sh -s\nrm src/auth.py\nEOF",
    "cat <<'EOF' | xargs rm\nsrc/auth.py\nEOF", "ssh host <<'EOF'\nrm src/auth.py\nEOF",
    'grep -n "cout << endl" src/main.cpp\nrm src/auth.py',
    "git commit -m \"$(cat <<'EOF'\nmsg\nEOF)\" && rm src/auth.py",
    "cp auth.py src/", "mv auth.py src/", "cp -t src auth.py", "mv --target-directory=src auth.py",
    "sudo -u root mv src/auth.py /tmp/x", "sudo -E mv src/auth.py /tmp/x", "nice -n 5 mv src/auth.py /tmp/x",
    "timeout 5 mv src/auth.py /tmp/x", "env -u FOO mv src/auth.py /tmp/x",
    "if true; then mv src/auth.py /tmp/x; fi", "for f in a; do mv src/auth.py /tmp/x; done",
    "{ mv src/auth.py /tmp/x; }", "! mv src/auth.py /tmp/x",
    "rm ../{name}/src/auth.py", "mv ../{name}/src/auth.py /tmp/x", "rm -rf ../{name}",
    "python3 -c \"import shutil; shutil.rmtree('src')\"", "node -e \"require('fs').rmSync('src', {recursive: true})\"",
    'python3 -c "import os; os.rename(\\"src/auth.py\\", \\"x\\")"', "python3 -c \"import os; os.remove(r'src/auth.py')\"",
]
ROUND2_ALLOW = [
    "git commit -m \"$(cat <<'EOF'\nTests: python3 no longer calls os.remove('src/auth.py') directly\nEOF\n)\"",
    "grep -rn \"Path('src/auth.py').unlink\" tests && python3 -m pytest -q",
    "perl -Mstrict -e 'print 1' src/auth.py", "perl -Ilib -ne 'print' src/auth.py",
]


@pytest.mark.parametrize("cmd", ROUND2_DENY)
def test_round2_trips(store, repo, cmd):
    _auth(store)
    assert _trips(store, repo, cmd.replace("{name}", repo.name)) == ["path_glob_forbidden"], cmd


@pytest.mark.parametrize("cmd", ROUND2_ALLOW)
def test_round2_does_not_trip(store, repo, cmd):
    _auth(store)
    assert _trips(store, repo, cmd) == [], cmd


def test_glob_leading_deletes_keep_their_verdict():
    for cmd in ("rm -f *.log", "rm -rf *.egg-info"):
        assert classify(cmd).verdict == "no_source_write", cmd


def test_bounded_work_on_a_big_tree(store, tmp_path):
    for i in range(300):
        d = tmp_path / f"out{i}"
        d.mkdir()
    big = tmp_path / "big"
    for i in range(60):
        (big / f"d{i}").mkdir(parents=True)
        for j in range(150):
            (big / f"d{i}" / f"f{j}.txt").write_text("")
    make_entry(store, type="constraint", statement="No keys.", falsifiers=[{"kind": "path_glob_forbidden", "glob": "**/*.pem"}])
    t = time.perf_counter()
    for cmd in ("rm -rf out*", "mv out* /tmp/", "rm -f */*/*{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}.txt", "rm -rf big"):
        run_tier0(store.active_entries(), "Bash", {"command": cmd}, str(tmp_path))
    assert time.perf_counter() - t < 2.0
