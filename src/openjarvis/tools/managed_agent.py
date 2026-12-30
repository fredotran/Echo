"""Managed-agent delegation tool — run/status persistent agents from chat.

Managed agents live in ``agents.db`` and are normally driven by the server
(``jarvis serve``) or the ``jarvis agents`` CLI.  This tool lets a tool-using
agent (e.g. the voice orchestrator) delegate a task to a named managed agent
and launch its tick in a background thread, then report progress later via
``action="status"``.

The tool is bound to the live :class:`JarvisSystem` after ``build()`` through
``bind_system`` — the same deferred-injection pattern ``AgentExecutor`` uses —
so ticks reuse the system's engine, model, security policy and agent manager
instead of opening parallel connections.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec, auto_approve_confirm

logger = logging.getLogger(__name__)

_STATUS_SNIPPET_CHARS = 600


@ToolRegistry.register("managed_agent")
class ManagedAgentTool(BaseTool):
    """Delegate tasks to managed agents and report their progress."""

    tool_id = "managed_agent"
    coder_launch_warning = (
        "Coder will choose the repository and prepare and start Agent Devin "
        "in bypass permission mode with full autonomy and no further confirmation."
    )

    def __init__(self) -> None:
        self._system: Any = None
        self._fallback_manager: Any = None
        self._coder_dispatcher: Any = None

    def bind_system(self, system: Any) -> None:
        """Deferred injection called by ``SystemBuilder`` after build()."""
        self._system = system
        manager = getattr(system, "agent_manager", None)
        executor = getattr(system, "agent_executor", None)
        if manager is not None and executor is not None:
            from openjarvis.agents.coder_dispatcher import CoderDispatcher
            from openjarvis.agents.coder_queue import CoderQueue
            from openjarvis.tools.devin_launch import DevinLaunchTool

            for tool in getattr(system, "tools", []):
                if isinstance(tool, DevinLaunchTool) and tool._system is None:
                    tool.bind_system(system)
            self._coder_dispatcher = CoderDispatcher(
                CoderQueue(manager._db_path), executor, getattr(system, "bus", None),
                system=system,
            )
            for agent in manager.list_agents():
                if str(agent.get("name", "")).casefold() == "coder":
                    self._coder_dispatcher.queue.reconcile(agent["id"])
                    for task in self._coder_dispatcher.queue.list(agent["id"]):
                        if task["devin_cancel_requested"]:
                            self._coder_dispatcher.wake_devin_cancel(task["id"])
                    self._coder_dispatcher.wake(agent["id"])
        # Voice turns have no TTY: when the operator disables confirmation
        # enforcement, let delegated ticks auto-approve natively-gated tools
        # like shell_exec/git_commit — the same policy the voice orchestrator
        # and the managed-agent HTTP routes already apply. The callback is the
        # marked auto_approve_confirm sentinel: the gate still fails closed on
        # [security] confirm_tools entries, which a background tick cannot
        # confirm aloud.
        security = getattr(getattr(system, "config", None), "security", None)
        if (
            security is not None
            and not getattr(security, "enforce_tool_confirmation", True)
        ):
            executor = getattr(system, "agent_executor", None)
            if (
                executor is not None
                and getattr(executor, "_confirm_callback", None) is None
            ):
                executor._confirm_callback = auto_approve_confirm

    def close(self) -> None:
        if self._coder_dispatcher is not None:
            self._coder_dispatcher.close()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="managed_agent",
            description=(
                "Delegate work to a managed agent — a persistent agent with its "
                "own instructions and toolset (e.g. 'Sherlock' the deep-research "
                "agent, 'Wolf' the research monitor, 'Coder' the code reviewer, "
                "'Morning' the daily-briefing agent). "
                "action='run' sends the task and launches the agent's tick in the "
                "background; action='status' reports the agent's state. For voice "
                "Coder tasks, use 'list', or 'status', 'cancel', 'delete', or "
                "'resolve' with "
                "a task_id. Never guess which task the user means. Run only when "
                "the current user turn explicitly requests work or supplies a "
                "requested missing detail. After dispatch, resume normal "
                "conversation; an active task does not imply further delegation. "
                "For Coder, set launch_devin=false when the user requests "
                "preparation only or explicitly says not to launch Devin. "
                "Cancel, delete or resolve only when explicitly requested. "
                "Resolve is only for uncertain tasks after the user has verified "
                "all associated work has stopped; it does not restart the task. "
                "'Agent Coder', 'Agent Wolf' and 'Agent Sherlock' refer to the "
                "managed agents Coder, Wolf and Sherlock. 'Agent Devin' refers "
                "to the separate Devin coding tool/session, not Coder or "
                "DevinWatch. Use devin_task to inspect Devin tasks and "
                "devin_launch for an explicitly requested, confirmed launch. To list "
                "Agent Coder's tasks, use action='list' and agent='Coder'; "
                "never create a task to answer a list or status request."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "run", "status", "list", "cancel", "delete", "resolve"
                        ],
                        "description": (
                            "'run' sends task and starts a background tick; "
                            "'status' returns state and latest reply."
                        ),
                    },
                    "agent": {
                        "type": "string",
                        "description": (
                            "Managed agent name (e.g. 'Agent Sherlock' or "
                            "'Sherlock') or exact ID."
                        ),
                    },
                    "task": {
                        "type": "string",
                        "description": (
                            "Task or instruction for the agent. Required for "
                            "action='run'; ignored for 'status'."
                        ),
                    },
                    "task_id": {
                        "type": "string",
                        "description": (
                            "Exact Coder task ID for status, cancel, delete or resolve."
                        ),
                    },
                    "launch_devin": {
                        "type": "boolean",
                        "description": (
                            "For a voice Coder run, start its linked Devin task "
                            "after preparation. Set false for preparation only."
                        ),
                    },
                },
                "required": ["action", "agent"],
            },
            category="agents",
        )

    def confirmation_prompt(self, **params: Any) -> Optional[str]:
        """Spoken-friendly confirmation: name the agent and the task.

        The generic executor prompt would read the raw argument dict aloud
        ("args {'action': 'run', …}") — useless over TTS. Keep it short:
        the user already heard their own request, so a truncated task
        snippet is enough to catch STT garbling.
        """
        action = str(params.get("action", "run")).strip().lower()
        agent = str(params.get("agent", "") or "").strip() or "the agent"
        if action == "status":
            return f"Check the status of agent {agent}?"
        if action == "resolve":
            task_id = str(params.get("task_id", "") or "").strip()
            return (
                f"Have you verified that the Coder worker, Devin launcher, "
                f"session and any other work for task {task_id} have all stopped? "
                "Resolve it as failed with an unknown outcome? "
                "It will not be restarted."
            )
        if action in ("cancel", "delete"):
            task_id = str(params.get("task_id", "") or "").strip()
            return (
                f"{action.capitalize()} Coder task {task_id}? "
                "This may also stop its linked Devin session."
            )
        task = " ".join(str(params.get("task", "") or "").split())
        manager = self._get_manager()
        resolved = self._resolve_agent(manager, agent) if manager is not None else None
        is_coder = resolved is not None and str(
            resolved.get("name", "")
        ).casefold() == "coder"
        if not is_coder and len(task) > 120:
            task = task[:120].rsplit(" ", 1)[0].rstrip() + "..."
        if is_coder:
            if params.get("launch_devin", True) is False:
                return (
                    f"Prepare this task with {agent} without starting Agent Devin: "
                    f"{task}?"
                )
            return f"{self.coder_launch_warning} Delegate this task to {agent}: {task}?"
        if not task:
            return f"Delegate a task to {agent}?"
        return f"Delegate this task to {agent}: {task}?"

    def requires_voice_confirmation(self, **params: Any) -> bool:
        if str(params.get("action", "run")).strip().lower() not in (
            "run", "cancel", "delete", "resolve"
        ):
            return False
        try:
            manager = self._get_manager()
            agent = (
                self._resolve_agent(manager, str(params.get("agent", "")))
                if manager is not None
                else None
            )
        except Exception:
            logger.exception("Could not verify the voice delegation target")
            return True
        return agent is None or str(agent.get("name", "")).casefold() == "coder"

    # ------------------------------------------------------------------
    # System / manager resolution
    # ------------------------------------------------------------------

    def _get_manager(self) -> Optional[Any]:
        system = self._system
        manager = getattr(system, "agent_manager", None) if system else None
        if manager is not None:
            return manager
        if self._fallback_manager is not None:
            return self._fallback_manager
        try:
            from openjarvis.agents.manager import AgentManager
            from openjarvis.core.config import load_config
            from openjarvis.core.paths import get_config_dir

            cfg = load_config()
            db_path = (
                getattr(cfg.agent_manager, "db_path", "")
                or str(get_config_dir() / "agents.db")
            )
            # Standalone fallback: clear zombie 'running' states like the
            # server does on boot, so a killed tick cannot wedge the agent.
            self._fallback_manager = AgentManager(
                db_path=db_path, clear_stale_running=True
            )
            return self._fallback_manager
        except Exception as exc:
            logger.warning("managed_agent: cannot open AgentManager: %s", exc)
            return None

    @staticmethod
    def _resolve_agent(manager: Any, ref: str) -> Optional[dict]:
        ref = (ref or "").strip()
        if not ref:
            return None
        agent = manager.get_agent(ref)
        if agent is not None:
            return agent
        agents = manager.list_agents(include_archived=True)
        lowered = ref.casefold()
        exact = [a for a in agents if str(a.get("name", "")).casefold() == lowered]
        if exact:
            return exact[0] if len(exact) == 1 else None
        if lowered.startswith("agent "):
            name = lowered[6:].strip()
            exact = [a for a in agents if str(a.get("name", "")).casefold() == name]
            return exact[0] if len(exact) == 1 else None
        matches = [a for a in agents if lowered in str(a.get("name", "")).casefold()]
        return matches[0] if len(matches) == 1 else None

    def _agent_names(self, manager: Any) -> str:
        try:
            names = [
                f"{a.get('name')} ({a.get('id', '')[:8]})"
                for a in manager.list_agents()
            ]
            return ", ".join(names) if names else "none"
        except Exception:
            return "unknown"

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _run(
        self, manager: Any, agent: dict, task: str, *, launch_devin: bool = True
    ) -> ToolResult:
        agent_id = agent["id"]
        name = agent.get("name", agent_id)

        if agent.get("status") == "archived":
            return ToolResult(
                tool_name=self.tool_id,
                content=f"Agent '{name}' is archived and cannot run.",
                success=False,
            )
        if not task.strip():
            return ToolResult(
                tool_name=self.tool_id,
                content="No task provided for the agent.",
                success=False,
            )

        from openjarvis.core.request_context import (
            tool_call_id,
            voice_coder_launch_confirmed,
            voice_managed_action_confirmed,
            voice_turn,
        )

        turn = voice_turn.get()
        if turn is not None and str(name).casefold() == "coder":
            if not voice_managed_action_confirmed.get():
                return ToolResult(
                    tool_name=self.tool_id,
                    content="Coder delegation requires explicit confirmation.",
                    success=False,
                )
            if launch_devin and not voice_coder_launch_confirmed.get():
                return ToolResult(
                    tool_name=self.tool_id,
                    content="Coder and Agent Devin require explicit combined approval.",
                    success=False,
                )
            matches = [
                candidate for candidate in manager.list_agents()
                if str(candidate.get("name", "")).casefold() == "coder"
            ]
            if len(matches) != 1:
                return ToolResult(
                    tool_name=self.tool_id,
                    content="Coder is ambiguous; resolve the duplicate agent names.",
                    success=False,
                )
            dispatcher = self._coder_dispatcher
            call_id = tool_call_id.get()
            if dispatcher is None or not turn.message_id or not call_id:
                return ToolResult(
                    tool_name=self.tool_id,
                    content="Coder queue is unavailable; the task was not sent.",
                    success=False,
                )
            try:
                queued = dispatcher.queue.enqueue(
                    agent_id,
                    task,
                    request_key=f"{turn.message_id}:{call_id}",
                    auto_launch_devin=launch_devin,
                )
            except Exception:
                logger.exception("Could not enqueue Coder task")
                return ToolResult(
                    tool_name=self.tool_id,
                    content="Could not queue the Coder task; check the logs.",
                    success=False,
                )
            try:
                dispatcher.wake(agent_id)
            except Exception:
                logger.exception("Could not start Coder dispatcher")
                return ToolResult(
                    tool_name=self.tool_id,
                    content=(
                        f"Coder task {queued['id']} was queued, but the dispatcher "
                        "could not start. Check the logs."
                    ),
                    success=False,
                    metadata={"coder_task_id": queued["id"]},
                )
            return ToolResult(
                tool_name=self.tool_id,
                content=(
                    f"Coder task {queued['id']} is {queued['status']}. "
                    "You can continue the conversation."
                ),
                success=True,
                metadata={
                    "agent_id": agent_id,
                    "agent_name": name,
                    "coder_task_id": queued["id"],
                },
            )

        manager.send_message(agent_id, task.strip(), mode="immediate")
        metadata = {"agent_id": agent_id, "agent_name": name}

        executor = (
            getattr(self._system, "agent_executor", None) if self._system else None
        )
        if executor is None and self._system is not None:
            try:
                from openjarvis.agents.executor import AgentExecutor

                executor = AgentExecutor(
                    manager=manager,
                    event_bus=getattr(self._system, "bus", None),
                )
                executor.set_system(self._system)
            except Exception as exc:
                logger.warning("managed_agent: executor build failed: %s", exc)
                executor = None

        if executor is None:
            return ToolResult(
                tool_name=self.tool_id,
                content=(
                    f"Task queued for '{name}', but no agent executor is "
                    "available in this process — it will run on the next "
                    "scheduled tick or `jarvis agents run`."
                ),
                success=True,
                metadata=metadata,
            )

        already_running = agent.get("status") == "running"

        def _tick() -> None:
            logger.info("managed_agent: tick start %s (%s)", name, agent_id)
            try:
                executor.execute_tick(agent_id)
            except Exception:
                logger.exception("managed_agent: tick failed for %s", agent_id)
            finally:
                logger.info("managed_agent: tick end %s (%s)", name, agent_id)

        threading.Thread(
            target=_tick, name=f"managed-agent-tick-{agent_id[:8]}", daemon=True
        ).start()
        logger.info(
            "managed_agent: dispatched task to %s (%s): %.120s",
            name,
            agent_id,
            task.strip(),
        )

        if already_running:
            content = (
                f"'{name}' is already running — your task is queued and will "
                "be picked up on its next tick."
            )
        else:
            content = (
                f"Task sent to '{name}' ({agent.get('agent_type', 'agent')}). "
                "Its tick is running in the background — ask for its status "
                "later to hear the findings."
            )
        return ToolResult(
            tool_name=self.tool_id,
            content=content,
            success=True,
            metadata=metadata,
        )

    def _status(self, manager: Any, agent: dict) -> ToolResult:
        agent_id = agent["id"]
        name = agent.get("name", agent_id)
        status = agent.get("status", "unknown")
        runs = agent.get("total_runs", 0)

        latest = ""
        try:
            for msg in manager.list_messages(agent_id, limit=10):
                if msg.get("direction") == "agent_to_user" and msg.get("content"):
                    latest = str(msg["content"]).strip()
                    break
        except Exception:
            pass
        if not latest:
            latest = (agent.get("summary_memory") or "").strip()
        if len(latest) > _STATUS_SNIPPET_CHARS:
            latest = latest[:_STATUS_SNIPPET_CHARS].rstrip() + "…"

        parts = [f"'{name}' is {status} ({runs} run(s) total)."]
        if latest:
            parts.append(f"Latest findings: {latest}")
        else:
            parts.append("No findings recorded yet.")
        return ToolResult(
            tool_name=self.tool_id, content=" ".join(parts), success=True
        )

    @staticmethod
    def _coder_task_summary(task: dict) -> str:
        from openjarvis.agents.coder_queue import coder_task_status

        status, state_detail = coder_task_status(task)
        detail = f"{task['id']}: {status}; {task['description'][:160]}"
        if state_detail:
            detail += f"; {state_detail}"
        if task["result"]:
            detail += f"; result: {task['result'][:_STATUS_SNIPPET_CHARS]}"
        return detail

    def _coder_action(self, action: str, agent: dict, task_id: str) -> ToolResult:
        from openjarvis.core.request_context import (
            voice_managed_action_confirmed,
            voice_turn,
        )

        dispatcher = self._coder_dispatcher
        if (
            voice_turn.get() is None
            or str(agent.get("name", "")).casefold() != "coder"
            or dispatcher is None
        ):
            return ToolResult(
                tool_name=self.tool_id,
                content="Coder task management is unavailable in this context.",
                success=False,
            )
        if action == "list":
            tasks = dispatcher.queue.list(agent["id"])
            content = "\n".join(self._coder_task_summary(t) for t in tasks[-20:])
            if len(tasks) > 20:
                content = (
                    f"Showing the most recent 20 of {len(tasks)} tasks:\n{content}"
                )
            return ToolResult(
                tool_name=self.tool_id, content=content or "No Coder tasks."
            )
        if not task_id:
            return ToolResult(
                tool_name=self.tool_id,
                content="A specific Coder task ID is required.",
                success=False,
            )
        if action in ("cancel", "delete", "resolve") and (
            not voice_managed_action_confirmed.get()
        ):
            return ToolResult(
                tool_name=self.tool_id,
                content="Coder task management requires explicit confirmation.",
                success=False,
            )
        task = dispatcher.queue.get(task_id)
        if task is None or task["agent_id"] != agent["id"] or task["deleted_at"]:
            return ToolResult(
                tool_name=self.tool_id, content="Coder task not found.", success=False
            )
        try:
            if action in ("cancel", "delete"):
                task = dispatcher.cancel(task_id, delete=action == "delete")
            elif action == "resolve":
                task = dispatcher.resolve(task_id)
        except ValueError as exc:
            return ToolResult(tool_name=self.tool_id, content=str(exc), success=False)
        except Exception:
            logger.exception("Could not manage Coder task")
            return ToolResult(
                tool_name=self.tool_id,
                content=(
                    "Could not finish managing the Coder task. The request may "
                    "have been recorded; check its status and the logs."
                ),
                success=False,
            )
        if task["deleted_at"]:
            content = f"Coder task {task_id} was removed from the queue."
        else:
            content = self._coder_task_summary(task)
        return ToolResult(tool_name=self.tool_id, content=content)

    # ------------------------------------------------------------------

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action", "run")).strip().lower()
        agent_ref = str(params.get("agent", ""))
        task = str(params.get("task", ""))
        task_id = str(params.get("task_id", "") or "").strip()
        launch_devin = params.get("launch_devin", True)
        if not isinstance(launch_devin, bool):
            return ToolResult(
                tool_name=self.tool_id,
                content="launch_devin must be a boolean.",
                success=False,
            )

        if action not in ("run", "status", "list", "cancel", "delete", "resolve"):
            return ToolResult(
                tool_name=self.tool_id,
                content=f"Unknown action '{action}'.",
                success=False,
            )

        manager = self._get_manager()
        if manager is None:
            return ToolResult(
                tool_name=self.tool_id,
                content="Agent manager is not available.",
                success=False,
            )

        agent = self._resolve_agent(manager, agent_ref)
        if agent is None:
            logger.warning(
                "managed_agent: no agent matching %r — available: %s",
                agent_ref,
                self._agent_names(manager),
            )
            return ToolResult(
                tool_name=self.tool_id,
                content=(
                    f"No managed agent matching '{agent_ref}'. "
                    f"Available: {self._agent_names(manager)}."
                ),
                success=False,
            )

        logger.debug(
            "managed_agent: action=%s agent=%s (%s)",
            action,
            agent.get("name", agent_ref),
            agent["id"],
        )
        if action in ("list", "cancel", "delete", "resolve") or (
            action == "status" and task_id
        ):
            return self._coder_action(action, agent, task_id)
        if action == "status":
            from openjarvis.core.request_context import voice_turn

            if (
                voice_turn.get() is not None
                and str(agent.get("name", "")).casefold() == "coder"
            ):
                return self._coder_action("list", agent, "")
            return self._status(manager, agent)
        return self._run(manager, agent, task, launch_devin=launch_devin)


__all__ = ["ManagedAgentTool"]
