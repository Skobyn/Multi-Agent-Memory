"""Which project a call belongs to, and what its paths are called there (docs/RESEARCH-2026-12-24.md).

A hook payload's ``cwd`` follows the agent: it changes after ``cd packages/api`` and is the worktree root in an
isolated subagent. Keying the ledger on it opened a different, empty ledger, so every user rule stopped applying.
The ledger belongs to the session's project (``CLAUDE_PROJECT_DIR``), and a linked git worktree belongs to its main
checkout, which is also how Claude Code shares auto memory.

Two views of a path are needed once the two directories differ:

- the *glob path*, relative to the project root, with a worktree mapped onto the main checkout (``src/a.py``), and
- the *real path*, for questions about what is on disk.

Git's own files are read directly: a subprocess would cost more than the rest of Tier 0.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path


class ProjectPath(str):
    """A path as globs name it, relative to the project root. ``real`` is the absolute path on disk, "" when the
    command does not say (an unexpanded shell variable)."""
    real: str = ""


def _read(path: Path) -> str:
    """A small git metadata file. Anything can sit at that name, so only a regular file, and only its first 4 KB."""
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise OSError(f"not a regular file: {path}")
    with open(path, "rb") as fh:
        return os.fsdecode(fh.read(4096)).strip()


def _worktree_main(top: Path) -> str | None:
    """The main checkout of the linked worktree whose ``.git`` file is in ``top``, else None. Git's own records must
    agree in both directions, so a submodule, a worktree of a bare repository or a planted ``.git`` file is not one."""
    try:
        text = _read(top / ".git")
        if not text.startswith("gitdir:"):
            return None
        gitdir = Path(os.path.realpath(top / text[len("gitdir:"):].strip()))
        common = Path(os.path.realpath(gitdir / _read(gitdir / "commondir")))
        if common.name != ".git" or gitdir.parent != common / "worktrees":
            return None
        if os.path.realpath(gitdir / _read(gitdir / "gitdir")) != os.path.realpath(top / ".git"):
            return None
        return str(common.parent)
    except (OSError, ValueError):
        return None


def _checkout(path: str | os.PathLike[str]) -> tuple[Path, bool] | None:
    """``(directory, is .git a file)`` for the nearest ``.git`` at or above ``path``."""
    p = Path(os.path.abspath(path))
    for d in (p, *p.parents):
        try:
            mode = os.stat(d / ".git").st_mode
        except (OSError, ValueError):
            continue
        return d, not stat.S_ISDIR(mode)
    return None


def project_root(session_dir: str | os.PathLike[str]) -> str:
    """The directory a session's ledger is filed under: ``session_dir``, or the same directory in the main checkout
    when the session started in a linked worktree."""
    found = _checkout(session_dir)
    main = _worktree_main(found[0]) if found and found[1] else None
    if main is None:
        return str(session_dir)
    return os.path.normpath(os.path.join(main, os.path.relpath(os.path.abspath(session_dir), found[0])))


def _own_worktree(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> tuple[str, str] | None:
    """``(worktree top, main checkout)`` when ``path`` is in a linked worktree of the repository that holds ``root``.
    Worktrees of other repositories are not mapped (``vendor/lib`` may be one), and a submodule or nested clone
    inside our worktree does not end the search."""
    found = _checkout(root)
    if not found or found[1]:
        return None
    main = os.path.realpath(found[0])
    p = Path(os.path.abspath(path))
    for d in (p, *p.parents):
        if str(d) in (main, str(found[0])):
            return None
        try:
            is_file = stat.S_ISREG(os.stat(d / ".git").st_mode)
        except (OSError, ValueError):
            continue
        if is_file and _worktree_main(d) == main:
            return str(d), str(found[0])
    return None


def linked_project(session_dir: str | os.PathLike[str], project: str) -> bool:
    """Does ``session_dir``, once a worktree of ``project``, still belong to it? Yes when the worktree was removed,
    even if a plain directory took its place; no when another repository did."""
    here, there = _checkout(session_dir), _checkout(project)
    return here is None or (there is not None and here[0] == there[0])


def tree_root(directory: str | os.PathLike[str], root: str | os.PathLike[str]) -> str:
    """Where the project root is on disk for work done in ``directory``: ``root``, or its counterpart in the linked
    worktree that holds ``directory``."""
    wt = _own_worktree(directory, root)
    return os.path.normpath(os.path.join(wt[0], os.path.relpath(root, wt[1]))) if wt else str(root)


def worktree_dirs(root: str | os.PathLike[str]) -> list[str]:
    """The linked worktrees git has on record for the repository that holds ``root``, as counterparts of ``root``."""
    found = _checkout(root)
    if not found or found[1]:
        return []
    out = []
    try:
        for d in sorted((found[0] / ".git" / "worktrees").iterdir())[:200]:
            try:
                top = os.path.dirname(os.path.join(d, _read(d / "gitdir")))
            except (OSError, ValueError):
                continue
            out.append(os.path.normpath(os.path.join(top, os.path.relpath(root, found[0]))))
    except OSError:
        pass
    return out


_LEADING_CD = re.compile(r"""\s*cd\s+(?:--\s+)?(?:"([^"$`\\]+)"|'([^']+)'|([^\s"'$`\\;&|<>()*?]+))\s*(?:&&|;|\n)""")
_ANY_CD = re.compile(r"\b(?:cd|pushd|popd)\b")


def command_dir(command: str, call_dir: str | os.PathLike[str]) -> str:
    """The directory a Bash command works in: that of a leading ``cd <dir> &&`` when it is the only directory change."""
    m = _LEADING_CD.match(command)
    if not m or _ANY_CD.search(command, m.end()):
        return str(call_dir)
    target = m.group(1) or m.group(2) or m.group(3)
    path = real_path(target, call_dir)
    if target == "-" or (not m.group(0).endswith("&&") and not os.path.isdir(path)):
        return str(call_dir)   # after ";" the rest runs even when the cd failed
    return path


def is_outside(rel: str) -> bool:
    return rel == ".." or rel.startswith("../") or os.path.isabs(rel)


def real_path(raw: str, call_dir: str | os.PathLike[str]) -> str:
    """The absolute path a tool call means by ``raw``, resolved against the directory the call runs in."""
    return os.path.normpath(os.path.join(str(call_dir), os.path.expanduser(raw)))


def glob_path(raw: str, root: str | os.PathLike[str], call_dir: str | os.PathLike[str]) -> ProjectPath:
    """``raw`` as a scope or falsifier glob names it: relative to the project root, worktrees mapped to the main
    checkout. A path outside the project stays relative (``../other/a.py``)."""
    if not raw or raw[0] in "$`":
        return ProjectPath(raw)
    real = real_path(raw, call_dir)

    def rel_to(path: str, base: str) -> str:
        return os.path.relpath(path, tree_root(path, base))
    try:
        rel = rel_to(real, str(root))
        if is_outside(rel):
            # the same project reached through a symlinked spelling (/tmp and /private/tmp on macOS)
            alt = rel_to(os.path.realpath(real), os.path.realpath(root))
            rel = rel if is_outside(alt) else alt
    except ValueError:   # another drive on Windows
        rel = raw
    # a directory operand must still match "src/**": "rm -r src/", "cp x src/.", "cp ../x ." in src
    slash = "/" if rel != "." and (raw in (".", "..") or raw.endswith(("/", "/.", "/.."))) else ""
    out = ProjectPath(rel + slash)
    out.real = real + slash
    return out
