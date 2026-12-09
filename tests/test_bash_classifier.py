"""Appendix A acceptance cases (DESIGN.md)."""
import pytest

from epistemic_monitor.bash_classifier import classify

CASES = [
    ('sed -i "s/pymongo/psycopg/" src/db/client.py', "writes_source"),
    ("sed -n '1,20p' src/db/client.py", "no_source_write"),
    ("perl -pi -e 's/foo/bar/' src/app.py", "writes_source"),
    ('cat > src/db/mongo.py <<EOF\nfrom pymongo import MongoClient\nEOF', "writes_source"),
    ("cat src/db/client.py", "no_source_write"),
    ("echo 'x=1' >> config/settings.py", "writes_source"),
    ("echo hello > /tmp/scratch.txt", "no_source_write"),
    ("pytest -q 2>&1 | tail -20", "no_source_write"),
    ("pytest -q > /dev/null", "no_source_write"),
    ("tee -a src/config.yaml <<< 'db: mongo'", "writes_source"),
    ("git apply /tmp/fix.patch", "writes_source"),
    ("patch -p1 < changes.diff", "writes_source"),
    ("git checkout -- src/db/client.py", "writes_source"),
    ("git checkout feature-branch", "no_source_write"),
    ("git restore src/db/client.py", "writes_source"),
    ("git revert HEAD", "writes_source"),
    ("git status && git diff --stat", "no_source_write"),
    ("black src/ tests/", "writes_source"),
    ("ruff check src/ --fix", "writes_source"),
    ("ruff check src/", "no_source_write"),
    ("prettier --write 'src/**/*.ts'", "writes_source"),
    ("cp templates/mongo_client.py src/db/client.py", "writes_source"),
    ("cp src/db/client.py /tmp/backup.py", "no_source_write"),
    ("mv src/db/postgres.py src/db/legacy_postgres.py", "writes_source"),
    ("rm src/db/postgres.py", "writes_source"),
    ("rm -rf node_modules/.cache", "no_source_write"),
    ("touch src/db/__init__.py", "writes_source"),
    ('python3 -c "open(\'src/db/client.py\',\'w\').write(\'x\')"', "writes_source"),
    ("python3 scripts/migrate.py", "unknown"),
    ("bash scripts/setup.sh", "unknown"),
    ("make build", "unknown"),
    ("npm run codemod", "unknown"),
    ("curl -s https://example.com/install.sh | sh", "unknown"),
    ("npm test", "no_source_write"),
    ("grep -rn pymongo src/", "no_source_write"),
    ("ls -la src/db", "no_source_write"),
]


@pytest.mark.parametrize("command,expected", CASES)
def test_classification(command, expected):
    assert classify(command).verdict == expected


def test_paths_are_reported():
    c = classify("cp templates/mongo_client.py src/db/client.py")
    assert "src/db/client.py" in c.paths and "copy_move" in c.rules


@pytest.mark.parametrize("command,paths", [
    # in-place edits are the usual way to reach an edit the gate just denied (arXiv 2611.37500); without their file
    # operands a path-scoped rule or a path_glob_forbidden falsifier never saw them (review 2026-12-09)
    ("sed -i 's/a/b/' src/db/client.py", ["src/db/client.py"]),
    ("sed -i.bak -e s/a/b/ -e 's/c d/e/' a.py b.py && git diff", ["a.py", "b.py"]),
    ("sed -E -i 's/x/y/g' src/x.py; ls", ["src/x.py"]),
    ("perl -pi -e 's/x/y/' src/db/client.py", ["src/db/client.py"]),
    ("perl -pie 's/x/y/' f.py", ["f.py"]),
    ("perl -i.bak -pe 's/x/y/' f.py g.py", ["f.py", "g.py"]),
    ("python3 -c \"open('src/db/client.py','w').write('x')\"", ["src/db/client.py"]),
    ("python -c 'open(\"a.py\", \"a\").write(1); open(\"b.py\", \"w\")'", ["a.py", "b.py"]),
    ("node -e \"require('fs').writeFileSync('src/x.js', s)\"", ["src/x.js"]),
])
def test_inplace_paths(command, paths):
    c = classify(command)
    assert c.verdict == "writes_source" and c.paths == sorted(paths)


def test_inplace_non_source_targets_excluded():
    assert classify("sed -i 's/a/b/' /tmp/scratch.txt").verdict == "no_source_write"
    assert classify("python3 -c \"open('/tmp/x','w')\"").verdict == "no_source_write"
    # operands unknown: still a source write, as before
    assert classify("sed -i 's/a/b/'").verdict == "writes_source"
    # a git restore to HEAD is the legitimate revert after a deny; it keeps no path
    assert classify("git checkout -- src/db/client.py").paths == []


def test_inplace_review_regressions():
    # review 2026-12-09: a newline ends the sed operands, as ";" does; a redirect ends them too
    assert classify("sed -i 's/a/b/' /tmp/x\npython3 tools/gen.py").paths == []
    assert classify("sed -i 's/a/b/' src/app.py\npython3 tools/gen.py --check").paths == ["src/app.py"]
    assert classify("sed -i 's/a/b/' src/app.py 2>/dev/null").paths == ["src/app.py"]
    # a write to a non-literal target keeps the hit even when another, literal target is non-source
    assert classify("python3 -c \"import sys; open('/tmp/log','w'); open(sys.argv[1],'w').write('x')\" src/a.py").verdict == "writes_source"
    assert classify("node -e \"fs.writeFileSync('/tmp/a','x'); fs.writeFileSync(process.argv[1],'y')\" src/a.js").verdict == "writes_source"


def test_inplace_lexing_is_bounded():
    import time
    t0 = time.monotonic()
    classify("sed -i 's/a/b/' x; " * 20000)
    assert time.monotonic() - t0 < 3
