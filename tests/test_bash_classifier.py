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


# --- write targets the rule regexes cannot capture (review 2026-12-01) -----------------------------------------
import pytest  # noqa: E402

from epistemic_monitor.bash_classifier import target_paths  # noqa: E402


@pytest.mark.parametrize("cmd,paths", [
    ('sed -i "s/pymongo/psycopg/" src/db/client.py', ["src/db/client.py"]),
    ("sed -i.bak -e s/a/b/ -e s/c/d/ a.py ./b.py", ["a.py", "b.py"]),
    ("sed -Ei s/a/b/ x.py", ["x.py"]),
    ("sed --in-place=.bak s/a/b/ src/y.py", ["src/y.py"]),
    ("sed -f fix.sed -i src/q.py", ["src/q.py"]),
    ("perl -pi -e 's/foo/bar/' src/app.py", ["src/app.py"]),
    ("perl -i.save -pe 's/x/y/' src/a.py", ["src/a.py"]),
    ('python3 -c "open(\'src/db/client.py\',\'w\').write(\'x\')"', ["src/db/client.py"]),
    ("node -e \"require('fs').writeFileSync('lib/x.js','y')\"", ["lib/x.js"]),
    ("git checkout HEAD -- src/a.py src/b.py", ["src/a.py", "src/b.py"]),
    ("git restore -s main src/c.py", ["src/c.py"]),
    ("cd repo && FOO=1 sed -i s/a/b/ src/x.py", ["src/x.py"]),
])
def test_write_targets(cmd, paths):
    r = classify(cmd)
    assert r.verdict == "writes_source" and r.paths == sorted(paths)


@pytest.mark.parametrize("cmd", ["sed -n 1p src/x.py", "sed -ne 1p src/x.py", "perl -ne 'print' src/a.py",
                                 "git checkout main", "sed -i s/a/b/ /tmp/scratch.py"])
def test_no_spurious_targets(cmd):
    assert classify(cmd).paths == []
    assert target_paths("sed -n 1p src/x.py") == []


@pytest.mark.parametrize("cmd,paths", [
    ("sed -i 's/x/y/g;s/a/b/' src/a.py", ["src/a.py"]),
    ("sed -i 's/a\\|b/c/' src/a.py", ["src/a.py"]),
    ("sed -i 's/a&b/c/' src/a.py", ["src/a.py"]),
    ("perl -pi.save -e 's/a/b/' f.py", ["f.py"]),
    ("perl -0pi -e 's/a/b/' g.py", ["g.py"]),
    ("sed -i '' 's/a/b/' f.py", ["f.py"]),
    ("sed -i -l 80 s/a/b/ f.py", ["f.py"]),
    ("sed -ni 's/a/b/p' h.py", ["h.py"]),
    ("sudo -u me sed -i s/a/b/ f.py", ["f.py"]),
    ("env -i sed -i s/a/b/ f.py", ["f.py"]),
    ("time -p sed -i s/a/b/ f.py", ["f.py"]),
])
def test_write_targets_review(cmd, paths):
    assert classify(cmd).paths == sorted(paths)


@pytest.mark.parametrize("cmd", [
    'git commit -m "docs: never run; sed -i s/x/y/ migrations/001.sql by hand"',
    "cat > /tmp/notes.md <<'EOF'\nsed -i s/a/b/ src/z.py\nEOF",
    "sed -i s/a/b/ $(git ls-files)",
    "git checkout -- .",
])
def test_no_targets_from_quotes_heredocs_or_expansions(cmd):
    assert classify(cmd).paths == []


def test_long_commands_stay_fast():
    import time
    t = time.monotonic()
    classify("sed -i " + "a;" * 50000 + " f")
    classify("x " * 50000)
    assert time.monotonic() - t < 2
