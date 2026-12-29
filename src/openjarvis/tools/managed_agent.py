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

    def __init__(self) -> None:
        self._system: Any = None
        self._fallback_manager: Any = None

    def bind_system(self, system: Any) -> None:
        """Deferred injection called by ``SystemBuilder`` after build()."""
        self._system = system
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
                "background; action='status' reports the agent's state and its "
                "latest findings. Use when the user asks to launch, task, or check "
                "on a named agent."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "status"],
                        "description": (
                            "'run' sends task and starts a background tick; "
                            "'status' returns state and latest reply."
                        ),
                    },
                    "agent": {
                        "type": "string",
                        "description": (
                            "Managed agent name (e.g. 'Sherlock') or ID."
                        ),
                    },
                    "task": {
                        "type": "string",
                        "description": (
                            "Task or instruction for the agent. Required for "
                            "action='run'; ignored for 'status'."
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
        task = " ".join(str(params.get("task", "") or "").split())
        if len(task) > 120:
            task = task[:120].rsplit(" ", 1)[0].rstrip() + "..."
        if not task:
            return f"Delegate a task to {agent}?"
        return f"Delegate this task to {agent}: {task}?"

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
        lowered = ref.lower()
        for a in agents:
            if str(a.get("name", "")).lower() == lowered:
                return a
        for a in agents:
            if lowered in str(a.get("name", "")).lower():
                return a
        return None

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

    def _run(self, manager: Any, agent: dict, task: str) -> ToolResult:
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

        manager.send_message(agent_id, task.strip(), mode="immediate")
        metadata = {"agent_id": agent_id, "agent_name": name}

        executor = getattr(self._system, "agent_executor", None) if self._system else None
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

    # ------------------------------------------------------------------

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action", "run")).strip().lower()
        agent_ref = str(params.get("agent", ""))
        task = str(params.get("task", ""))

        if action not in ("run", "status"):
            return ToolResult(
                tool_name=self.tool_id,
                content=f"Unknown action '{action}' — use 'run' or 'status'.",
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
        if action == "status":
            return self._status(manager, agent)
        return self._run(manager, agent, task)


__all__ = ["ManagedAgentTool"]
