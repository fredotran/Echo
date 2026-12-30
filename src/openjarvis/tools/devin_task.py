"""Devin task tool — prepare and inspect Devin CLI tasks, never launches.

Safe counterpart to ``devin_launch``: it wraps the non-destructive parts
of the ``devin-task`` workflow so a managed agent can do its whole job
without ``shell_exec``. Starting a session stays exclusive to the
confirmation-gated ``devin_launch`` tool — this module has no code path
that reaches ``devin-task start`` or the ``devin`` binary itself. A Coder
request may separately authorize its linked launch at delegation time.

Read actions (``status``/``list``) return bounded task metadata — id,
state, repo, exit code — and deliberately never surface raw session logs:
out.log is unrestricted Devin output, not something a managed agent
should ingest back into its context.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_DEVIN_TASK = os.environ.get(
    "DEVIN_TASK_BIN",
    str(Path.home() / ".local" / "bin" / "devin-task"),
)
_TASKS_ROOT = Path(
    os.environ.get(
        "DEVIN_TASKS_ROOT",
        str(Path.home() / ".openjarvis" / "devin-tasks"),
    )
)
_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ACTIONS = ("prepare", "status", "list")
_TIMEOUT = 60.0
_MAX_BRIEF_BYTES = 65_536


class _BadParams(ValueError):
    """Raised when the tool call cannot map to a valid argv."""


def _bounded_state(task_dir: Path) -> str:
    """One compact status line: id, state, repo, exit code — never logs."""
    meta: dict = {}
    try:
        meta = json.loads((task_dir / "meta.json").read_text())
    except (OSError, json.JSONDecodeError):
        pass
    try:
        state = (task_dir / "status").read_text().strip() or "unknown"
    except OSError:
        state = "unknown"
    repo = Path(str(meta.get("repo") or "?")).name
    line = f"{task_dir.name}  {state}  {repo}"
    try:
        line += f"  exit_code={(task_dir / 'exit_code').read_text().strip()}"
    except OSError:
        pass
    return line


@ToolRegistry.register("devin_task")
class DevinTaskTool(BaseTool):
    """Prepare and inspect Devin CLI tasks — cannot start sessions."""

    tool_id = "devin_task"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="devin_task",
            description=(
                "Prepare and inspect Devin CLI coding tasks via the "
                "devin-task wrapper. Actions: 'prepare' (create a task from "
                "a repo + brief and print its task id), 'status' (one task "
                "or all), 'list' (all tasks). Returns bounded state only — "
                "never session logs. This tool can NEVER start a session — "
                "launching is exclusively devin_launch's job, and it asks "
                "for user confirmation first. 'Agent Devin' refers to Devin "
                "CLI, not the managed agents Coder or DevinWatch."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(_ACTIONS),
                        "description": "Subcommand to run.",
                    },
                    "repo": {
                        "type": "string",
                        "description": (
                            "'prepare' only: path to the target repository "
                            "directory."
                        ),
                    },
                    "brief": {
                        "type": "string",
                        "description": (
                            "'prepare' only: path to an existing brief file. "
                            "Use brief_text instead to write the brief "
                            "inline."
                        ),
                    },
                    "brief_text": {
                        "type": "string",
                        "description": (
                            "'prepare' only: inline brief content, stored "
                            "to a file for you. Either brief or brief_text "
                            "is required."
                        ),
                    },
                    "slug": {
                        "type": "string",
                        "description": (
                            "'prepare' only: optional short slug for the "
                            "task id (repo name is used when omitted)."
                        ),
                    },
                    "task_id": {
                        "type": "string",
                        "description": (
                            "'status' only: restrict to this task id "
                            "(printed by prepare)."
                        ),
                    },
                },
                "required": ["action"],
            },
            category="system",
            timeout_seconds=_TIMEOUT,
        )

    @staticmethod
    def _fail(content: str, **metadata: Any) -> ToolResult:
        return ToolResult(
            tool_name="devin_task",
            content=content,
            success=False,
            metadata=metadata,
        )

    def _build_prepare_args(self, params: dict) -> tuple[list[str], Optional[str]]:
        repo = str(params.get("repo") or "").strip()
        brief = str(params.get("brief") or "").strip()
        brief_text = params.get("brief_text")
        slug = str(params.get("slug") or "").strip()
        if not repo:
            raise _BadParams("'prepare' needs a 'repo' path.")
        repo_path = Path(repo).expanduser()
        if not repo_path.is_dir():
            raise _BadParams(f"'repo' is not a directory: {repo!r}")
        tmp_brief: Optional[str] = None
        if brief_text is not None:
            brief_text = str(brief_text)
            if len(brief_text.encode("utf-8")) > _MAX_BRIEF_BYTES:
                raise _BadParams(
                    f"brief_text exceeds {_MAX_BRIEF_BYTES} bytes."
                )
            fd, tmp_brief = tempfile.mkstemp(suffix=".md", prefix="devin-brief-")
            with os.fdopen(fd, "w") as fh:
                fh.write(brief_text)
            brief = tmp_brief
        if not brief:
            raise _BadParams(
                "'prepare' needs 'brief' (path) or 'brief_text' (inline)."
            )
        brief_path = Path(brief).expanduser()
        if not brief_path.is_file():
            if tmp_brief:
                os.unlink(tmp_brief)
            raise _BadParams(f"'brief' is not a file: {brief!r}")
        if brief_path.stat().st_size > _MAX_BRIEF_BYTES:
            if tmp_brief:
                os.unlink(tmp_brief)
            raise _BadParams(f"brief file exceeds {_MAX_BRIEF_BYTES} bytes.")
        args = [
            _DEVIN_TASK, "prepare", "--repo", str(repo_path), "--brief", str(brief_path)
        ]
        if slug:
            args += ["--slug", slug]
        return args, tmp_brief

    def _run(
        self, args: list[str], timeout: float = _TIMEOUT
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=timeout
        )

    def _refresh_states(self) -> None:
        """Trigger devin-task's liveness refresh; output is discarded."""
        try:
            self._run([_DEVIN_TASK, "status"], timeout=15.0)
        except subprocess.TimeoutExpired:
            pass

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action", "") or "").strip()
        if action not in _ACTIONS:
            return self._fail(
                f"Unknown action {action!r}. Supported: {', '.join(_ACTIONS)}. "
                "This tool can never start sessions — use devin_launch "
                "(which asks the user first)."
            )
        if not Path(_DEVIN_TASK).exists():
            return self._fail(f"devin-task wrapper not found at {_DEVIN_TASK}")

        if action == "prepare":
            from openjarvis.core.request_context import coder_execution

            context = coder_execution.get()
            tmp_brief: Optional[str] = None
            try:
                args, tmp_brief = self._build_prepare_args(params)
            except _BadParams as exc:
                return self._fail(str(exc))
            try:
                proc = self._run(args)
            except subprocess.TimeoutExpired:
                if context is not None:
                    context.mark_uncertain("Devin preparation timed out")
                return self._fail("devin-task prepare timed out.")
            except OSError:
                if context is not None:
                    context.mark_uncertain("Devin preparation could not be verified")
                raise
            finally:
                if tmp_brief:
                    try:
                        os.unlink(tmp_brief)
                    except OSError:
                        pass
            content = ((proc.stdout or "") + (proc.stderr or "")).strip()
            if context is not None:
                from openjarvis.tools.devin_launch import _read_meta, _task_dir

                directory = _task_dir(content)
                if (
                    proc.returncode != 0
                    or directory is None
                    or _read_meta(directory).get("id") != content
                ):
                    context.mark_uncertain("Prepared Devin task could not be verified")
                    return self._fail("Prepared Devin task could not be verified.")
                try:
                    context.link_devin(content)
                except ValueError:
                    context.mark_uncertain("Prepared Devin task could not be linked")
                    return self._fail("Prepared Devin task could not be linked.")
            return ToolResult(
                tool_name="devin_task",
                content=content or f"devin-task prepare exited {proc.returncode}",
                success=proc.returncode == 0,
                metadata={"action": action, "returncode": proc.returncode},
            )

        # status / list — refresh liveness, then report bounded state only.
        task_id = str(params.get("task_id") or "").strip()
        if task_id and not _ID_RE.match(task_id):
            return self._fail(f"Invalid task id: {task_id!r}")
        self._refresh_states()
        dirs = sorted(
            (d for d in _TASKS_ROOT.iterdir() if d.is_dir()),
            key=lambda d: d.name,
            reverse=True,
        ) if _TASKS_ROOT.is_dir() else []
        if task_id:
            dirs = [d for d in dirs if d.name == task_id]
            if not dirs:
                return self._fail(f"Unknown devin task id: {task_id!r}")
        if not dirs:
            return ToolResult(
                tool_name="devin_task",
                content=f"no tasks under {_TASKS_ROOT}",
            )
        content = "\n".join(_bounded_state(d) for d in dirs[:50])
        return ToolResult(
            tool_name="devin_task",
            content=content,
            metadata={"action": action, "tasks": len(dirs)},
        )


__all__ = ["DevinTaskTool"]
