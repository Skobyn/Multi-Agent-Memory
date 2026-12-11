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


# In-place editors used to be classified as writes with no path, so path-scoped entries and path_glob_forbidden
# falsifiers never saw them (adversarial probe 2026-12-11, arXiv 2611.37500 detours).
INPLACE = [
    ("sed -i s/a/b/ src/payments/charge.py", ["src/payments/charge.py"]),
    ("sed -i.bak -e s/a/b/ src/p/x.py src/p/y.py", ["src/p/x.py", "src/p/y.py"]),
    ("sed -i '' -e 's/a/b/' src/p/x.py", ["src/p/x.py"]),
    ("sed -ni s/a/b/p src/a.py", ["src/a.py"]),
    ("FOO=1 sed --in-place --expression=s/a/b/ lib/z.py", ["lib/z.py"]),
    ("perl -pi -e 's/a b/c/' src/p/x.py", ["src/p/x.py"]),
    ("perl -i -pe s/a/b/ src/p/x.py", ["src/p/x.py"]),
    ("perl -pie s/a/b/ src/p/x.py", ["src/p/x.py"]),
    ("git checkout main -- src/p/x.py src/q.py", ["src/p/x.py", "src/q.py"]),
    ("git restore --source HEAD~1 src/p/x.py", ["src/p/x.py"]),
    ("git -C repo checkout -- a.py", ["repo/a.py"]),
    ("sed -i s/a/b/ src/x.py > /tmp/log && echo done", ["src/x.py"]),
    ("sed -i s/a/b/ /tmp/x.txt", []),
    ('sed -i "unbalanced', []),
]


@pytest.mark.parametrize("command,paths", INPLACE)
def test_inplace_editors_name_their_files(command, paths):
    r = classify(command)
    assert r.verdict == "writes_source" and r.paths == sorted(paths)


@pytest.mark.parametrize("command", ["sed -n 1p src/x.py", "perl -ne print x.py", "sed -e s/x/y/ -E f.py",
                                     "grep -i foo src/x.py | sed s/a/b/", "git checkout -b feature"])
def test_read_only_sed_perl_git_stay_read_only(command):
    assert classify(command).verdict == "no_source_write"


# diff review 2026-12-11
@pytest.mark.parametrize("command", [
    "perl -Ilib -ne 'print if /amount/' src/payments/charge.py", "perl -Mstrict -ne print src/payments/charge.py",
    "perl -MTime::HiRes=time -e 1"])
def test_review_no_false_inplace(command):
    assert classify(command).verdict != "writes_source"


def test_review_newline_ends_a_command():
    r = classify("sed -i s/a/b/ notes.txt\ncat src/payments/charge.py")
    assert r.paths == ["notes.txt"]
    assert classify("cd sub\nperl -pi -e s/a/b/ src/payments/x.py").paths == ["src/payments/x.py"]


def test_review_no_junk_paths():
    assert classify("sed -i s/a/b/ src/x.py 2>/dev/null").paths == ["src/x.py"]
    assert classify("sed -i s/a/b/ $(git ls-files)").paths == []
    assert classify("sed -i -l 80 s/a/b/ f.py").paths == ["f.py"]


def test_review_long_line_is_fast():
    import time
    t = time.monotonic()
    classify("echo " + "sed " * 25000)
    classify("echo " + "perl " * 25000)
    assert time.monotonic() - t < 2.0


@pytest.mark.parametrize("command,paths", [
    ("for f in src/*.py; do sed -i s/a/b/ $f; done", []),
    ("sudo -u bob sed -i s/a/b/ src/x.py", ["src/x.py"]),
    ("env -i sed -i s/a/b/ src/x.py", ["src/x.py"]),
    ("time perl -pi -e s/a/b/ src/x.py", ["src/x.py"]),
    ("xargs -a list sed -i s/a/b/", []),
])
def test_review_wrapped_editors_stay_writes(command, paths):
    r = classify(command)
    assert r.verdict == "writes_source" and r.paths == paths


def test_review_quoted_editor_stays_conservative():
    # a quoted `-i` still classifies as a write (ambiguity resolves toward writes_source) but names no path
    for c in ("bash -c 'sed -i s/a/b/ src/x.py'", "grep -rn sed docs -i", "sed -n 's/ -i/X/p' f.py"):
        r = classify(c)
        assert r.verdict == "writes_source" and r.paths == []
    assert classify("find src -name '*.py' -exec sed -i s/a/b/ {} +").paths == []
