"""`rvm update`: bring a copy installed from a git clone to the latest version."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(root: Path, *args: str) -> str:
    try:
        p = subprocess.run(["git", *args], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise SystemExit("error: git not found: install it and try again") from None
    if p.returncode:
        raise SystemExit(f"error: git {' '.join(args)} failed\n{p.stdout.strip()}")
    return p.stdout.strip()


def _dependencies(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r"^dependencies = \[.*?^\]", text, re.S | re.M)
    return found.group(0) if found else ""


def update(root: Path = ROOT) -> None:
    if not (root / ".git").exists():
        # A running program cannot replace its own files on Windows: uv has to do it.
        raise SystemExit("this copy is managed by uv: close rvm and run\n  uv tool upgrade rvm")
    before, deps = _git(root, "rev-parse", "HEAD"), _dependencies(root)
    print("downloading the latest version...")
    _git(root, "pull", "--ff-only")
    after = _git(root, "rev-parse", "HEAD")
    if after == before:
        print("already up to date")
        return
    print(_git(root, "log", "--format=  %h %s", f"{before}..{after}"))
    if _dependencies(root) != deps:
        print(f'dependencies changed: close rvm and run\n  uv tool install --force --editable "{root}"')
    print("updated: if rvm is open, close it and start it again")
