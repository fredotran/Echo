"""Default directory allow-list for the filesystem tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional


def validate_allowed_dirs(allowed_dirs: object) -> List[str]:
    """Validate an active policy without interpreting None as an ambient default."""
    if not isinstance(allowed_dirs, (list, tuple)) or any(
        not isinstance(directory, (str, os.PathLike))
        or not isinstance(os.fspath(directory), str)
        or not os.fspath(directory).strip()
        for directory in allowed_dirs
    ):
        raise ValueError("security.allowed_dirs must be a list of non-empty paths")
    return [os.fspath(directory) for directory in allowed_dirs]


def file_tool_kwargs(name: str, config: Any = None) -> dict[str, Any]:
    """Bind native file tools to the caller's config when one was supplied."""
    if (
        name
        not in {
            "file_read",
            "file_list",
            "file_write",
            "apply_patch",
            "browser_screenshot",
        }
        or config is None
    ):
        return {}
    kwargs: dict[str, Any] = {
        "allowed_dirs": validate_allowed_dirs(config.security.allowed_dirs)
    }
    if name in {"file_write", "apply_patch"}:
        kwargs["require_dir"] = bool(
            getattr(config.security, "require_write_dir", False)
        )
    return kwargs


def bare_write_path_error(path_str: str) -> Optional[str]:
    """Error message when *path_str* has no directory component, else None.

    A bare filename (``x.py``, ``./x.py``) would silently land in the
    process working directory — ambiguous for conversational agents, so
    write tools can refuse it and tell the model to ask the user where
    the file belongs. ``~`` and absolute paths always carry a directory.
    """
    candidate = Path(path_str.strip()).expanduser()
    if candidate.parent != Path("."):
        return None
    return (
        f"Refused: '{path_str}' names a file but no folder, so the "
        "destination is ambiguous. Ask the user which folder or file to "
        "use, then retry with a path that includes a directory — e.g. "
        "'src/openjarvis/tools/name.py', '~/name.py', or an absolute "
        "path. For the current directory, pass its absolute path."
    )


def resolve_allowed_dirs(allowed_dirs: Optional[List[str]]) -> List[str]:
    """Return *allowed_dirs*, or ``[security] allowed_dirs`` from the config.

    An explicit empty list keeps the historical unrestricted behaviour. Invalid
    or unreadable configuration must never silently remove a restriction.
    """
    if allowed_dirs is None:
        from openjarvis.core.config import load_config

        allowed_dirs = load_config().security.allowed_dirs
    return validate_allowed_dirs(allowed_dirs)
