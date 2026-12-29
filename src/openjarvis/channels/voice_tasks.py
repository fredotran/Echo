"""In-memory board of the work Hydro performs for spoken requests.

A request becomes a task once it triggers a tool. Tool events of the voice
turn are its steps; managed agents and Devin sessions outlive the turn, so
their steps keep following the background work.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from openjarvis.core.events import Event, EventBus, EventType

_MAX_TASKS = 50
_MAX_STEPS = 40
_DETAIL_CHARS = 200
_RESULT_CHARS = 2000
_INTERNAL_TOOLS = frozenset({"think", "llm", "text_to_speech"})
_DETAIL_KEYS = ("task", "query", "task_id", "url", "path", "location", "city")
_CATEGORIES = (
    ("coding", ("devin_", "git_", "file_", "shell_", "code_", "apply_patch", "repl")),
    ("web", ("web_search", "http_request", "browser_")),
    ("research", ("knowledge_", "scan_chunks", "retrieval", "pdf_")),
)


def _clip(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _detail(arguments: Any) -> str:
    if not isinstance(arguments, dict):
        return ""
    for key in _DETAIL_KEYS:
        value = arguments.get(key)
        if value:
            # Query strings can carry credentials.
            text = str(value).split("?", 1)[0] if key == "url" else value
            return _clip(text, _DETAIL_CHARS)
    return ""


def _category(tools: list[str], delegated: bool) -> str:
    for category, prefixes in _CATEGORIES:
        if any(tool.startswith(prefixes) for tool in tools):
            return category
    return "agent" if delegated else "other"


class VoiceTaskBoard:
    """Follow voice requests from the event bus; never persisted."""

    def __init__(self, bus: Optional[EventBus]) -> None:
        self._lock = threading.Lock()
        self._tasks: deque = deque(maxlen=_MAX_TASKS)
        self._ticks: deque = deque(maxlen=_MAX_TASKS)
        self._current: Optional[dict] = None
        self._next_id = 1
        if bus is not None:
            bus.subscribe(EventType.TOOL_CALL_START, self._on_tool_start)
            bus.subscribe(EventType.TOOL_CALL_END, self._on_tool_end)
            bus.subscribe(EventType.AGENT_TICK_START, self._on_tick_start)
            bus.subscribe(EventType.AGENT_TICK_END, self._on_tick_end)
            bus.subscribe(EventType.AGENT_TICK_ERROR, self._on_tick_end)

    # -- voice turn ------------------------------------------------------------

    def begin(self, request: str) -> None:
        with self._lock:
            self._current = {
                "id": self._next_id,
                "request": request,
                "started_at": time.time(),
                "active": True,
                "steps": [],
            }
            self._next_id += 1

    def end(self) -> None:
        with self._lock:
            if self._current is not None:
                self._current["active"] = False
                self._current = None

    def confirmation_started(self, prompt: str) -> None:
        with self._lock:
            if self._current is not None:
                self._add_step(
                    self._current, "confirmation", _clip(prompt, _RESULT_CHARS),
                    status="waiting",
                )

    def confirmation_ended(self, approved: bool) -> None:
        with self._lock:
            if self._current is None:
                return
            for step in self._current["steps"]:
                if step["status"] == "waiting":
                    step["status"] = "declined"
                    if approved:
                        # The approved tool call adds its own step.
                        self._current["steps"].remove(step)
                    return

    # -- events ----------------------------------------------------------------

    def _add_step(
        self, owner: dict, tool: str, detail: str, *, status: str = "running"
    ) -> None:
        if owner is self._current and owner not in self._tasks:
            self._tasks.append(owner)
        owner["steps"].append({
            "tool": tool,
            "label": tool.replace("_", " "),
            "detail": detail,
            "status": status,
            "started_at": time.time(),
        })
        del owner["steps"][:-_MAX_STEPS]

    def _owner(self, agent_id: Any) -> Optional[dict]:
        for tick in reversed(self._ticks):
            if tick["agent_id"] == agent_id and tick["status"] == "running":
                return tick
        return self._current

    def _on_tool_start(self, event: Event) -> None:
        tool = str(event.data.get("tool") or "")
        if not tool or tool in _INTERNAL_TOOLS:
            return
        with self._lock:
            owner = self._owner(event.data.get("agent"))
            if owner is not None:
                self._add_step(owner, tool, _detail(event.data.get("arguments")))

    def _on_tool_end(self, event: Event) -> None:
        tool = event.data.get("tool")
        metadata = event.data.get("metadata") or {}
        with self._lock:
            owner = self._owner(event.data.get("agent"))
            if owner is None:
                return
            step = next(
                (
                    s for s in owner["steps"]
                    if s["tool"] == tool and s["status"] == "running"
                ),
                None,
            )
            if step is None:
                return
            if not event.data.get("success"):
                step["status"] = "failed"
                step["result"] = _clip(event.data.get("result"), _DETAIL_CHARS)
                return
            step["status"] = "done"
            if tool == "managed_agent" and metadata.get("agent_id"):
                step["agent_id"] = metadata["agent_id"]
                step["label"] = str(metadata.get("agent_name") or step["label"])
                # A fast tick may already have started, or even finished.
                step["tick"] = next(
                    (
                        t for t in self._ticks
                        if t["agent_id"] == step["agent_id"]
                        and t["started_at"] >= step["started_at"]
                    ),
                    None,
                )
            elif tool == "devin_launch" and metadata.get("task_dir"):
                step["label"] = "Devin"
                step["devin_dir"] = Path(metadata["task_dir"])

    def _on_tick_start(self, event: Event) -> None:
        agent_id = event.data.get("agent_id")
        tick = {
            "agent_id": agent_id,
            "status": "running",
            "started_at": time.time(),
            "steps": [],
            "result": "",
        }
        with self._lock:
            self._ticks.append(tick)
            for task in self._tasks:
                for step in task["steps"]:
                    if step.get("agent_id") == agent_id and step["tick"] is None:
                        step["tick"] = tick

    def _on_tick_end(self, event: Event) -> None:
        failed = event.event_type == EventType.AGENT_TICK_ERROR
        with self._lock:
            for tick in reversed(self._ticks):
                if (
                    tick["agent_id"] == event.data.get("agent_id")
                    and tick["status"] == "running"
                ):
                    tick["status"] = "failed" if failed else "done"
                    text = event.data.get("error" if failed else "result")
                    tick["result"] = str(text or "").strip()[:_RESULT_CHARS]
                    return

    # -- snapshot --------------------------------------------------------------

    def snapshot(self) -> list[dict]:
        """Return tasks, most recent first, as JSON-serializable data."""
        with self._lock:
            return [self._task_view(task) for task in reversed(self._tasks)]

    def _task_view(self, task: dict) -> dict:
        steps = [self._step_view(step) for step in task["steps"]]
        tools = [s["tool"] for s in task["steps"]]
        for step in task["steps"]:
            tools += [s["tool"] for s in (step.get("tick") or {}).get("steps", [])]
        statuses = [step["status"] for step in steps]
        if "waiting" in statuses:
            status = "waiting"
        elif task["active"] or "running" in statuses:
            status = "running"
        elif "queued" in statuses:
            status = "queued"
        else:
            # A failed attempt followed by a working one is still a success.
            status = statuses[-1] if statuses else "done"
        # Devin and agent states are derived, so changes are noticed here.
        if task.get("status") != status:
            task["status"] = status
            task["updated_at"] = time.time()
        return {
            "id": task["id"],
            "request": task["request"],
            "category": _category(tools, "managed_agent" in tools),
            "status": status,
            "started_at": task["started_at"],
            "updated_at": task["updated_at"],
            "steps": steps,
        }

    @staticmethod
    def _step_view(step: dict) -> dict:
        status = step["status"]
        result = step.get("result", "")
        children: list[dict] = []
        if step.get("agent_id"):
            tick = step["tick"]
            if tick is None:
                status = "queued"
            else:
                status, result = tick["status"], tick["result"]
                children = [
                    {k: s[k] for k in ("label", "detail", "status")}
                    for s in tick["steps"]
                ]
        elif step.get("devin_dir"):
            from openjarvis.tools.devin_launch import live_status

            status = live_status(step["devin_dir"])
            if status not in ("running", "done"):
                result = f"Devin session {status}"
                status = "failed"
        return {
            "label": step["label"],
            "detail": step["detail"],
            "status": status,
            "result": result,
            "steps": children,
        }
