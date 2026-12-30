"""Devin CLI launch tool — gated start of bypass-mode coding sessions.

Managed agents prepare tasks with ``devin-task prepare``. A direct launch
requires confirmation; the Coder dispatcher may instead launch the one linked
task covered by an earlier explicit voice confirmation.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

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
_START_TIMEOUT = 20.0


def _task_dir(task_id: str) -> Optional[Path]:
    if not _ID_RE.match(task_id):
        return None
    d = _TASKS_ROOT / task_id
    return d if d.is_dir() else None


def _read_meta(task_dir: Path) -> dict:
    try:
        return json.loads((task_dir / "meta.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _status(task_dir: Path) -> str:
    status_file = task_dir / "status"
    if not status_file.exists():
        return "unknown"
    return status_file.read_text().strip()


def live_status(task_dir: Path) -> str:
    """Current state of a started task, without writing the status file.

    ``devin-task`` only persists ``running`` -> terminal transitions when one
    of its own commands runs, so derive them here the same way.
    """
    try:
        status = _status(task_dir)
        if status != "running":
            return status
        exit_code = task_dir / "exit_code"
        if exit_code.exists():
            return "done" if exit_code.read_text().strip() == "0" else "failed"
        os.kill(int((task_dir / "pid").read_text().strip()), 0)
    except PermissionError:
        return "running"
    except (OSError, ValueError):
        return "crashed"
    return "running"


@ToolRegistry.register("devin_launch")
class DevinLaunchTool(BaseTool):
    """Launch a prepared Devin CLI session (bypass permissions) for a task."""

    tool_id = "devin_launch"

    def __init__(self) -> None:
        self._system: Any = None

    def bind_system(self, system: Any) -> None:
        self._system = system

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="devin_launch",
            description=(
                "Launch a prepared Devin CLI coding session in bypass "
                "permission mode. The task must have been prepared beforehand "
                "(devin-task prepare / Coder agent) and be in 'prepared' state. "
                "Returns the task id; the session then runs asynchronously — "
                "poll with devin-task status or the DevinWatch agent. "
                "'Agent Devin' refers to this Devin CLI session, not Coder "
                "or DevinWatch. Launch only on an explicit request and "
                "after user confirmation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": (
                            "Task id printed by `devin-task prepare`, e.g. "
                            "'20261228-233504-my-repo'."
                        ),
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional Devin model override (family slug, alias "
                            "or UID, e.g. 'swe-2-1-max'). Omit for the account "
                            "default. Free tiers: swe-2-1, swe-2, swe-2-flash "
                            "base variants — avoid '-lightning'/'-priority'."
                        ),
                    },
                },
                "required": ["task_id"],
            },
            category="system",
            requires_confirmation=True,
            timeout_seconds=_START_TIMEOUT,
        )

    def confirmation_prompt(self, **params: Any) -> str:
        task_id = str(params.get("task_id", ""))
        d = _task_dir(task_id)
        meta = _read_meta(d) if d else {}
        repo = meta.get("repo") or "unknown repo"
        bsha = str(meta.get("brief_sha256") or "")[:12] or "unversioned"
        logger.debug("devin_launch: asking confirmation for task %r", task_id)
        return (
            f"Launch a Devin CLI session in BYPASS permission mode on "
            f"'{repo}' for task '{task_id}' (brief {bsha})? Devin will run "
            f"with full autonomy — no further confirmations inside the "
            f"session."
        )

    def execute(self, **params: Any) -> ToolResult:
        task_id = str(params.get("task_id", "")).strip()
        if not task_id:
            return ToolResult(
                tool_name="devin_launch",
                content="No task_id provided.",
                success=False,
            )
        d = _task_dir(task_id)
        if d is None:
            logger.warning("devin_launch: rejected unknown/invalid task id %r", task_id)
            return ToolResult(
                tool_name="devin_launch",
                content=f"Unknown or invalid devin task id: {task_id!r}",
                success=False,
            )
        st = _status(d)
        if st != "prepared":
            logger.warning(
                "devin_launch: task %r is '%s', not 'prepared' — refusing",
                task_id,
                st,
            )
            return ToolResult(
                tool_name="devin_launch",
                content=(
                    f"Task {task_id} is in state '{st}', not 'prepared'. "
                    "Only freshly prepared tasks can be launched."
                ),
                success=False,
                metadata={"task_id": task_id, "status": st},
            )
        if not Path(_DEVIN_TASK).exists():
            logger.error("devin_launch: wrapper missing at %s", _DEVIN_TASK)
            return ToolResult(
                tool_name="devin_launch",
                content=f"devin-task wrapper not found at {_DEVIN_TASK}",
                success=False,
            )
        model = str(params.get("model") or "").strip()
        logger.info(
            "devin_launch: starting task %r (repo=%s, model=%s)",
            task_id,
            _read_meta(d).get("repo", "?"),
            model or "default",
        )
        env = dict(os.environ)
        if model:
            env["DEVIN_MODEL"] = model
        if self._system is None:
            return ToolResult(
                tool_name="devin_launch",
                content=(
                    "Cannot verify Coder tasks without a bound system; launch refused."
                ),
                success=False,
            )
        queue = None
        linked_task = None
        if self._system is not None:
            manager = getattr(self._system, "agent_manager", None)
            if manager is None:
                return ToolResult(
                    tool_name="devin_launch",
                    content="Cannot verify linked Coder tasks; launch refused.",
                    success=False,
                )
            from openjarvis.agents.coder_queue import CoderQueue
            from openjarvis.core.request_context import coder_launch_approval

            approval = coder_launch_approval.get()
            if approval is not None and approval.devin_task_id != task_id:
                return ToolResult(
                    tool_name="devin_launch",
                    content="The approval does not cover this Devin task.",
                    success=False,
                )

            try:
                queue = CoderQueue(manager._db_path)
                guard = (
                    approval.start_lock
                    if approval is not None and approval.start_lock is not None
                    else nullcontext()
                )
                with guard:
                    if approval is not None and approval.stopped and approval.stopped():
                        raise ValueError("The Coder dispatcher is stopping")
                    linked_task = queue.begin_devin_launch(
                        task_id,
                        approved_coder_task_id=(
                            approval.coder_task_id if approval is not None else None
                        ),
                    )
            except Exception:
                logger.exception("Could not verify the linked Coder task")
                if queue is not None:
                    queue.close()
                return ToolResult(
                    tool_name="devin_launch",
                    content="Cannot launch the linked Coder task; check the logs.",
                    success=False,
                )
        resolved = False
        launch_error = ""
        try:
            proc = subprocess.run(
                [_DEVIN_TASK, "start", task_id],
                capture_output=True,
                text=True,
                timeout=_START_TIMEOUT,
                env=env,
            )
            resolved = True
            if proc.returncode != 0 and approval is not None:
                details = ((proc.stdout or "") + (proc.stderr or "")).strip()
                launch_error = (
                    f"Agent Devin launch failed (exit {proc.returncode}): {details}"
                )
        except subprocess.TimeoutExpired:
            logger.warning("devin_launch: devin-task start timed out for %r", task_id)
            return ToolResult(
                tool_name="devin_launch",
                content=(
                    "devin-task start timed out; its outcome is uncertain. "
                    "Inspect the launcher and scope before resolving the task."
                ),
                success=False,
            )
        finally:
            if queue is not None:
                try:
                    if linked_task is not None:
                        linked = (
                            queue.end_devin_launch(linked_task, error=launch_error)
                            if resolved
                            else queue.mark_devin_launch_uncertain(linked_task)
                        )
                        for tool in getattr(self._system, "tools", []):
                            dispatcher = getattr(tool, "_coder_dispatcher", None)
                            if dispatcher is not None:
                                if linked["devin_cancel_requested"]:
                                    dispatcher.wake_devin_cancel(linked_task)
                                elif not linked["devin_launch_uncertain"]:
                                    dispatcher.wake(linked["agent_id"])
                                break
                finally:
                    queue.close()
        content = (proc.stdout or "") + (proc.stderr or "")
        logger.info(
            "devin_launch: devin-task start %r exited %d: %s",
            task_id,
            proc.returncode,
            content.strip()[:300],
        )
        if not content.strip():
            content = f"devin-task start {task_id} exited {proc.returncode}"
        return ToolResult(
            tool_name="devin_launch",
            content=content.strip(),
            success=proc.returncode == 0,
            metadata={
                "task_id": task_id,
                "returncode": proc.returncode,
                "task_dir": str(d),
            },
        )


__all__ = ["DevinLaunchTool"]
