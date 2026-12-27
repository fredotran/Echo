"""A compact snapshot of the working directory for system prompts.

Coding assistants orient themselves with a file tree and the project
README before touching code. This module produces the same minimal
context — the full top-level listing plus one-line "contents" summaries
of the important directories — so tool-using agents know what they are
looking at without spending tool calls on ``ls``.

The snapshot is deliberately shallow: it answers "what kind of project
is this and where do things live", not "show me every file". Deeper
exploration stays with the file/shell tools.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

# Directory names that are never listed — VCS metadata, virtualenvs,
# dependency trees, and build output are noise in a prompt.
_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "venv",
        "env",
        "site-packages",
        "node_modules",
        "bower_components",
        "vendor",
        "dist",
        "build",
        "target",
        "out",
        "coverage",
        ".next",
        ".nuxt",
        ".turbo",
        ".cache",
        ".idea",
        ".vscode",
    }
)

# Names that usually carry the project's source or docs — listed first
# so the budget is spent on what matters when the snapshot is truncated.
_EXPAND_PRIORITY = (
    "src",
    "lib",
    "app",
    "apps",
    "pkg",
    "packages",
    "source",
    "code",
    "core",
    "engine",
    "agents",
    "tools",
    "modules",
    "cli",
    "tests",
    "test",
    "docs",
    "doc",
    "configs",
    "config",
    "scripts",
    "script",
    "examples",
    "example",
    "deploy",
    "infra",
    "rust",
    "frontend",
    "desktop",
    "assets",
    "server",
    "client",
    "api",
    "web",
    "docker",
)
_PRIORITY_RANK = {name: i for i, name in enumerate(_EXPAND_PRIORITY)}

# Pure source-container names: their immediate children get a contents
# line too, revealing the module layout (e.g. ``src/openjarvis/``).
_DEEP_PARENT_NAMES = frozenset(
    {"src", "lib", "app", "apps", "pkg", "packages", "source", "code"}
)

# Bounds keep the section small enough for every prompt.
_MAX_TOP_LEVEL = 40
_MAX_EXPANSION_LINES = 30
_MAX_CHILDREN = 14  # names shown per "path/: …" line before ", … N more"

_README_CANDIDATES = ("README.md", "README.rst", "README.txt", "readme.md")
_README_MAX_CHARS = 1200


def _sort_key(name: str) -> tuple:
    return (_PRIORITY_RANK.get(name.lower(), len(_EXPAND_PRIORITY)), name.lower())


def _visible_children(path: Path) -> List[os.DirEntry]:
    """Sorted, non-hidden, non-skipped entries of *path*; [] on OS error."""
    try:
        entries = [
            e
            for e in os.scandir(path)
            if not e.name.startswith(".") and e.name not in _SKIP_DIRS
        ]
    except OSError:
        return []
    return sorted(entries, key=lambda e: _sort_key(e.name))


def _entry_label(entry: os.DirEntry) -> str:
    return entry.name + ("/" if entry.is_dir() else "")


def _contents_line(rel_path: str, path: Path) -> str:
    """One ``rel_path/: child, child, …`` summary line for a directory."""
    children = _visible_children(path)
    shown = children[:_MAX_CHILDREN]
    names = [_entry_label(e) for e in shown]
    remaining = len(children) - len(shown)
    body = ", ".join(names) if names else "(empty)"
    if remaining > 0:
        body += f", … {remaining} more"
    return f"{rel_path}/: {body}"


def project_snapshot(root: Path) -> str:
    """Return the directory snapshot text for *root*, or "" on failure."""
    try:
        if not root.is_dir():
            return ""
    except OSError:
        return ""

    top = _visible_children(root)
    shown_top = top[:_MAX_TOP_LEVEL]
    lines = [_entry_label(e) for e in shown_top]
    remaining_top = len(top) - len(shown_top)
    if remaining_top > 0:
        lines.append(f"… {remaining_top} more")

    expansion: List[str] = []
    for entry in shown_top:
        if len(expansion) >= _MAX_EXPANSION_LINES or not entry.is_dir():
            continue
        expansion.append(_contents_line(entry.name, Path(entry.path)))
        # Reveal one more level inside pure source containers so the
        # module layout (src/<package>/…) is visible, not just its name.
        if entry.name.lower() in _DEEP_PARENT_NAMES:
            for sub in _visible_children(Path(entry.path)):
                if len(expansion) >= _MAX_EXPANSION_LINES:
                    break
                if sub.is_dir():
                    expansion.append(
                        _contents_line(f"{entry.name}/{sub.name}", Path(sub.path))
                    )

    if expansion:
        lines += ["", *expansion]
    return "\n".join(lines)


def readme_excerpt(root: Path) -> str:
    """Return the first lines of the project README, or "" if absent."""
    for name in _README_CANDIDATES:
        path = root / name
        try:
            if not path.is_file():
                continue
            # Read a bounded prefix only — a README excerpt never needs
            # more, and a huge file should not be loaded into memory.
            # +8 bytes guarantees >_README_MAX_CHARS chars even for
            # 4-byte UTF-8, so the truncation marker still fires.
            with path.open("rb") as fh:
                raw = fh.read(_README_MAX_CHARS * 4 + 8)
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        text = text.strip()
        if len(text) > _README_MAX_CHARS:
            text = text[:_README_MAX_CHARS].rstrip() + "\n…"
        return text
    return ""


__all__ = ["project_snapshot", "readme_excerpt"]
