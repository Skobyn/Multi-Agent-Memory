"""Appendix A acceptance cases (DESIGN.md)."""
import pytest

from epistemic_monitor.bash_classifier import WRITES_SOURCE, classify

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


def test_inplace_and_python_writes_name_their_targets():
    # a path-scoped entry saw no target for these, so a denied Edit re-done this way went unchecked (2026-12-05)
    assert classify("sed -i s/a/b/ third_party/x.py").paths == ["third_party/x.py"]
    assert classify("sed -i.bak -e s/a/b/ -e s/c/d/ a.py b.py && echo ok").paths == ["a.py", "b.py"]
    assert classify("sed -i '' 's/a/b/' m.py").paths == ["m.py"]
    assert classify("sed -i.save s/a/b/ k.py").paths == ["k.py"]
    assert classify("perl -i -pe s/a/b/ q.py").paths == ["q.py"]
    assert classify("perl -pi -e s/a/b/ src/q.py").paths == ["src/q.py"]
    assert classify("python3 -c \"open('third_party/x.py','w').write('1')\"").paths == ["third_party/x.py"]
    # targets never downgrade the verdict: a misparse must fail toward writes_source (review of the diff)
    for cmd in ("sed -i s/a/b/ /tmp/x", "sed -i 's,X, /tmp/,;s,a,b,' src/app.py",
                "sed -i --expression=s/a/b/ src/app.py /tmp/x", "sed -i s/a/b/ /tmp/../home/u/src/app.py",
                "python3 -c \"import sys; open('/tmp/log','w'); open(sys.argv[1],'w')\" src/app.py"):
        assert classify(cmd).verdict == WRITES_SOURCE, cmd
    assert classify("sed -i --expression=s/a/b/ src/app.py").paths == ["src/app.py"]
    assert classify("sed -i s/a/b/ /tmp/../src/app.py").paths == ["/tmp/../src/app.py"]
    assert classify("sed -i s/a/b/").verdict == WRITES_SOURCE   # no operand seen: stays conservative
