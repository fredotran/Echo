"""File list tool — bounded directory listing with path validation.

Companion to ``file_read``: it answers "what files exist here" without
needing ``shell_exec`` for ``ls``/``find``. Names and types only — never
file contents — so it stays a ``file:read`` capability.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._paths import resolve_allowed_dirs
from openjarvis.tools._stubs import BaseTool, ToolSpec

_DEFAULT_MAX_ENTRIES = 200
_HARD_MAX_ENTRIES = 2000
_DEFAULT_MAX_DEPTH = 1
_HARD_MAX_DEPTH = 3
# Directories never enumerated: dead code kept for archive only — agents
# must not explore it as if it were the live tree.
_SKIP_DIRS = {"deprecated"}


@ToolRegistry.register("file_list")
class FileListTool(BaseTool):
    """List directory contents with optional directory restrictions."""

    tool_id = "file_list"

    def __init__(
        self,
        allowed_dirs: Optional[List[str]] = None,
    ) -> None:
        self._allowed_dirs = [
            Path(d).expanduser().resolve() for d in resolve_allowed_dirs(allowed_dirs)
        ]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="file_list",
            description=(
                "List the contents of a directory — entry names and types "
                "only, never file contents. Use it to explore a repository "
                "layout before reading specific files with file_read."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to list.",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": (
                            "Levels to descend (default 1 = flat listing, "
                            "max 3)."
                        ),
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": (
                            "Max entries returned (default 200, max 2000)."
                        ),
                    },
                    "include_hidden": {
                        "type": "boolean",
                        "description": (
                            "Include dotfiles and dot-dirs (e.g. .git). "
                            "Default false."
                        ),
                    },
                },
                "required": ["path"],
            },
            category="filesystem",
        )

    def _is_path_allowed(self, path: Path) -> bool:
        """Check if path is within allowed directories."""
        if not self._allowed_dirs:
            return True
        resolved = path.resolve()
        return any(
            resolved == d or resolved.is_relative_to(d) for d in self._allowed_dirs
        )

    @staticmethod
    def _bounded_int(params: dict, key: str, default: int, hard_max: int) -> int:
        try:
            value = int(params.get(key) or default)
        except (TypeError, ValueError):
            value = default
        return max(1, min(value, hard_max))

    def execute(self, **params: Any) -> ToolResult:
        raw = str(params.get("path", "") or "")
        if not raw:
            return ToolResult(
                tool_name="file_list", content="No path provided.", success=False
            )
        path = Path(raw).expanduser()
        if not path.is_absolute() and self._allowed_dirs:
            # A relative name means "inside the sandbox", not the process cwd.
            path = self._allowed_dirs[0] / path
        if not self._is_path_allowed(path):
            return ToolResult(
                tool_name="file_list",
                content=f"Access denied: {raw} is outside the allowed directories.",
                success=False,
            )
        if not path.exists():
            return ToolResult(
                tool_name="file_list",
                content=f"Not found: {raw}",
                success=False,
            )
        if not path.is_dir():
            return ToolResult(
                tool_name="file_list",
                content=f"Not a directory: {raw}",
                success=False,
            )

        max_depth = self._bounded_int(params, "max_depth", _DEFAULT_MAX_DEPTH, _HARD_MAX_DEPTH)
        max_entries = self._bounded_int(
            params, "max_entries", _DEFAULT_MAX_ENTRIES, _HARD_MAX_ENTRIES
        )
        include_hidden = bool(params.get("include_hidden"))

        lines: list[str] = []
        truncated = False
        # BFS bounded by depth and entry count — symlinked dirs are listed
        # but never traversed, so link loops cannot spin.
        queue: list[Tuple[Path, int]] = [(path, 0)]
        while queue and not truncated:
            current, depth = queue.pop(0)
            try:
                children = list(os.scandir(current))
            except OSError:
                continue
            children.sort(
                key=lambda e: (
                    not e.is_dir(follow_symlinks=False),
                    e.name.lower(),
                )
            )
            for child in children:
                if len(lines) >= max_entries:
                    truncated = True
                    break
                if not include_hidden and child.name.startswith("."):
                    continue
                is_dir = child.is_dir(follow_symlinks=False)
                if is_dir and child.name in _SKIP_DIRS:
                    continue
                rel = Path(child.path).relative_to(path)
                suffix = "/" if is_dir else ("@" if child.is_symlink() else "")
                lines.append(f"{rel}{suffix}")
                if is_dir and depth + 1 < max_depth:
                    queue.append((Path(child.path), depth + 1))
        if queue:
            truncated = True

        content = "\n".join(lines) if lines else "(empty directory)"
        if truncated:
            content += f"\n… truncated at {max_entries} entries"
        return ToolResult(
            tool_name="file_list",
            content=content,
            metadata={"entries": len(lines), "truncated": truncated},
        )


__all__ = ["FileListTool"]
