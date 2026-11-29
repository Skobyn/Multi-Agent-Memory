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
