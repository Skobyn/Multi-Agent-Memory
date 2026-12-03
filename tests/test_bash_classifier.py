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
    ("sed -i 's/a/b/' src/auth.py", ["src/auth.py"]),
    ("sed -i -e 's/a/b/' src/a.py src/b.py", ["src/a.py", "src/b.py"]),
    ("sed -i '' 's/a/b/' src/bsd.py", ["src/bsd.py"]),
    ("sed -i -f fix.sed src/a.py", ["src/a.py"]),
    ("sed -i s/a/b/ /tmp/x src/c.py", ["src/c.py"]),
    ("perl -pi -e 's/a/b/' src/auth.py", ["src/auth.py"]),
    ("perl -i -pe 's/a/b/' src/auth.py", ["src/auth.py"]),
    ("git checkout -- src/auth.py", ["src/auth.py"]),
    ("git checkout HEAD -- src/auth.py", ["src/auth.py"]),
    ("git restore src/auth.py", ["src/auth.py"]),
    ("git restore --staged src/auth.py", []),
    ("git restore --staged --worktree src/auth.py", ["src/auth.py"]),
    ("sed -n 1,5p src/auth.py", []),
    ("sed -Ei 's/a/b/' src/x.py", ["src/x.py"]),
    ("sed -e 's/a/b/' -i src/y.py", ["src/y.py"]),
    ("sed --in-place 's/a/b/' src/z.py", ["src/z.py"]),
    ("git checkout HEAD src/auth.py", ["src/auth.py"]),
    ("git restore -s HEAD~1 src/f.py", ["src/f.py"]),
    ("find . -exec sed -i 's/a/b/' {} +", []),
    # review 2026-12-03: none of these edits src/auth.py, and none may name it
    ("sed 's/ -i//' src/auth.py > out.txt", ["out.txt"]),
    ("perl -Mstrict -ne 'print if /x/' src/auth.py > out.txt", ["out.txt"]),
    ('gh pr create --body "Repro: git restore src/auth.py; then run tests"', []),
    ("git commit -F - <<'EOF'\nRevert with git checkout -- src/auth.py\nEOF", []),
    ("sed -i 's/a/b/' src/util.py\ncat src/auth.py", ["src/util.py"]),
    ("git checkout main", []),
])
def test_inplace_operands_are_named(command, paths):
    """RESEARCH-2026-12-03: an in-place editor's targets must reach path-scoped rules (arXiv 2611.37500)."""
    assert sorted(classify(command).paths) == sorted(paths)


def test_long_commands_classify_fast():
    import time
    t = time.monotonic()
    classify("git restore a " * 2000)
    classify("\n".join(f"git checkout -- src/pkg/m{i}.py" for i in range(600)))
    assert time.monotonic() - t < 1


@pytest.mark.parametrize("command,plain", [
    ("pytest tests/test_auth.py 2>&1 | tail", True),
    ("cat src/auth.py | head", True),
    ("git log -- src/auth.py", True),
    ("cat x > src/auth.py", False),
    ("python3 - <<'EOF'\nopen('src/auth.py','w')\nEOF", False),
    ("find . -name '*.py' -exec rm {} +", False),
])
def test_is_plain_read(command, plain):
    from epistemic_monitor.bash_classifier import is_plain_read
    assert is_plain_read(command) is plain
