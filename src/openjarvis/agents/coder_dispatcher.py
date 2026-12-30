"""Dispatch individually queued Coder requests through the managed executor."""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from openjarvis.agents.coder_queue import CoderQueue
from openjarvis.agents.errors import AgentTickCancelled
from openjarvis.core.events import EventType
from openjarvis.core.request_context import CoderExecution, coder_execution

logger = logging.getLogger(__name__)


class CoderDispatcher:
    def __init__(
        self, queue: CoderQueue, executor: Any, bus: Any, *, system: Any = None
    ) -> None:
        self.queue = queue
        self._executor = executor
        self._bus = bus
        self._system = system
        self._cancel_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = threading.Event()
        self._queue_closed = False
        self._workers = 0
        self._active: dict[str, str] = {}
        self._cancelling: set[str] = set()
        self._cancel_again: set[str] = set()
        if bus is not None:
            bus.subscribe(EventType.AGENT_TICK_END, self._on_tick_end)
            bus.subscribe(EventType.AGENT_TICK_ERROR, self._on_tick_end)

    def _on_tick_end(self, event: Any) -> None:
        agent_id = event.data.get("agent_id")
        with self._state_lock:
            if self._closed.is_set():
                return
            pending = agent_id and any(
                task["status"] == "queued" for task in self.queue.list(agent_id)
            )
        if pending:
            self.wake(agent_id)

    def wake(self, agent_id: str) -> None:
        with self._state_lock:
            if self._closed.is_set():
                return
            self._workers += 1
            try:
                threading.Thread(
                    target=self._run_worker,
                    args=(agent_id,),
                    name=f"coder-queue-{agent_id[:8]}",
                    daemon=True,
                ).start()
            except Exception:
                self._workers -= 1
                raise

    def _run_worker(self, agent_id: str) -> None:
        try:
            self._drain(agent_id)
        finally:
            with self._state_lock:
                self._workers -= 1
            self._maybe_close()

    def close(self) -> None:
        if self._bus is not None:
            self._bus.unsubscribe(EventType.AGENT_TICK_END, self._on_tick_end)
            self._bus.unsubscribe(EventType.AGENT_TICK_ERROR, self._on_tick_end)
        with self._state_lock:
            self._closed.set()
            for task_id, token in self._active.items():
                try:
                    self.queue.interrupt(
                        task_id, token, "Hydro stopped during execution"
                    )
                except ValueError:
                    logger.debug("Coder task completed while Hydro was stopping")
                except Exception:
                    logger.exception("Could not record interrupted Coder task")
        self._maybe_close()

    def _maybe_close(self) -> None:
        with self._state_lock:
            with self._cancel_lock:
                if (
                    not self._closed.is_set()
                    or self._workers
                    or self._cancelling
                    or self._queue_closed
                ):
                    return
                self._queue_closed = True
        self.queue.close()

    def cancel(self, task_id: str, *, delete: bool = False) -> dict:
        with self._state_lock:
            if self._closed.is_set():
                raise ValueError("Coder dispatcher is stopping")
            task = (
                self.queue.request_delete(task_id)
                if delete
                else self.queue.request_cancel(task_id)
            )
        if task["devin_cancel_requested"]:
            self.wake_devin_cancel(task_id)
        return task

    def resolve(self, task_id: str) -> dict:
        """Resolve only after the user has verified all external work stopped."""
        from openjarvis.agents.devin_cancel import verify_devin_scope_stopped
        from openjarvis.tools.devin_launch import _read_meta, _task_dir, live_status

        with self._state_lock:
            if self._closed.is_set():
                raise ValueError("Coder dispatcher is stopping")
            task = self.queue.get(task_id)
            if task is None or task["deleted_at"] is not None:
                raise ValueError("Unknown task")
            if task["status"] != "interrupted" and not task["devin_launch_uncertain"]:
                raise ValueError("Task is not in a recoverable uncertain state")
            if task["devin_launching"] and not task["devin_launch_uncertain"]:
                raise ValueError("The Devin launch is still in progress")
            devin_id = task["devin_task_id"]
            if devin_id:
                directory = _task_dir(devin_id)
                if directory is None or _read_meta(directory).get("id") != devin_id:
                    raise ValueError("The linked Devin task could not be verified")
                if live_status(directory) == "running":
                    raise ValueError("The linked Devin launcher is still running")
                try:
                    verify_devin_scope_stopped(devin_id)
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc
            result = self.queue.resolve_uncertain(task_id, task["updated_at"])
        self.wake(task["agent_id"])
        return result

    def wake_devin_cancel(self, task_id: str) -> None:
        with self._cancel_lock:
            if self._closed.is_set():
                return
            if task_id in self._cancelling:
                self._cancel_again.add(task_id)
                return
            self._cancelling.add(task_id)
        try:
            threading.Thread(
                target=self._cancel_devin,
                args=(task_id,),
                name=f"coder-cancel-{task_id[:8]}",
                daemon=True,
            ).start()
        except Exception:
            with self._cancel_lock:
                self._cancelling.discard(task_id)
            raise

    def _cancel_devin(self, task_id: str) -> None:
        settled = None
        try:
            from openjarvis.agents.devin_cancel import stop_devin_scope
            from openjarvis.tools.devin_launch import _read_meta, _task_dir, live_status

            task = self.queue.get(task_id)
            if task is None or not task["devin_cancel_requested"]:
                return
            if task["devin_launching"] and not task["devin_launch_uncertain"]:
                self.queue.note_devin_cancel_error(
                    task_id, "Waiting for the Devin launch outcome"
                )
                return
            devin_id = task["devin_task_id"]
            directory = _task_dir(devin_id)
            if directory is None or _read_meta(directory).get("id") != devin_id:
                raise RuntimeError("The linked Devin task could not be verified")
            state = live_status(directory)
            if task["devin_launching"]:
                if state != "running":
                    raise RuntimeError(
                        "Devin launch outcome is uncertain; "
                        "manual verification required"
                    )
                stop_devin_scope(devin_id)
                self.queue.end_devin_launch(task_id, clear_uncertain=True)
                settled = self.queue.settle_devin_cancel(task_id)
                return
            if state not in ("running", "prepared", "done", "failed", "crashed"):
                raise RuntimeError(f"Devin state is uncertain: {state}")
            stop_devin_scope(
                devin_id, allow_absent=state in ("prepared", "done", "failed")
            )
            outcome = {
                "done": "completed", "failed": "failed", "crashed": "failed"
            }.get(state, "cancelled")
            settled = self.queue.settle_devin_cancel(task_id, status=outcome)
        except Exception as exc:
            logger.warning("Could not confirm Devin cancellation: %s", exc)
            try:
                self.queue.settle_devin_cancel(task_id, error=str(exc))
            except Exception:
                logger.exception("Could not record Devin cancellation error")
        finally:
            with self._cancel_lock:
                self._cancelling.discard(task_id)
                retry = task_id in self._cancel_again
                self._cancel_again.discard(task_id)
            if retry:
                self.wake_devin_cancel(task_id)
            if settled is not None and not settled["devin_cancel_requested"]:
                try:
                    self.wake(settled["agent_id"])
                except Exception:
                    logger.exception("Could not resume the Coder queue")
            self._maybe_close()

    def _drain(self, agent_id: str) -> None:
        while True:
            try:
                with self._state_lock:
                    if self._closed.is_set():
                        return
                    task = self.queue.claim_next(agent_id)
                    if task is not None:
                        self._active[task["id"]] = task["claim_token"]
            except Exception:
                logger.exception("Could not claim the next Coder task")
                return
            if task is None:
                return
            task_id = task["id"]
            token = task["claim_token"]

            def cancellation_requested() -> bool:
                current = self.queue.get(task_id)
                return (
                    self._closed.is_set()
                    or current is None
                    or current["status"] != "running"
                )

            try:
                context = CoderExecution(
                    link_devin=lambda devin_id: self.queue.link_devin(
                        task_id, token, devin_id
                    ),
                    mark_uncertain=lambda reason: self.queue.interrupt(
                        task_id, token, reason
                    ),
                )
                context_token = coder_execution.set(context)
                try:
                    result, error = self._executor.execute_coder_task(
                        task, cancellation_requested
                    )
                finally:
                    coder_execution.reset(context_token)
                if isinstance(error, AgentTickCancelled):
                    status, content, devin_id = "cancelled", "", None
                elif error is not None:
                    status, content, devin_id = "failed", str(error), None
                elif result is None:
                    status, content, devin_id = "failed", "No result returned", None
                else:
                    devin_id = _prepared_devin_id(result)
                    if task["auto_launch_devin"] and not devin_id:
                        status = "failed"
                        content = (
                            "Coder did not prepare an Agent Devin task. "
                            f"{result.content}"
                        )
                    else:
                        status = "prepared" if devin_id else "completed"
                        content = result.content
                finished = self.queue.finish(
                    task_id, token, status, result=content, devin_task_id=devin_id
                )
                if finished["devin_cancel_requested"]:
                    self.wake_devin_cancel(task_id)
                elif (
                    finished["status"] == "prepared"
                    and finished["auto_launch_devin"]
                    and finished["devin_task_id"]
                ):
                    self._launch_approved_devin(finished)
            except Exception:
                # The worker may have left external effects in progress. Keep
                # the claim held instead of retrying or reporting completion.
                logger.exception("Coder task ended in an uncertain state")
                try:
                    current = self.queue.get(task_id)
                    if current is not None and current["claim_token"] == token:
                        self.queue.interrupt(
                            task_id, token, "Execution ended in an uncertain state"
                        )
                    elif current is not None and current["status"] == "prepared":
                        if (
                            current["auto_launch_devin"]
                            and not current["devin_launching"]
                        ):
                            self.queue.fail_unstarted_auto_launch(
                                task_id, "Agent Devin launch could not be initiated."
                            )
                        else:
                            self.queue.mark_auto_launch_uncertain(
                                task_id, "Agent Devin launch outcome is uncertain."
                            )
                except Exception:
                    logger.exception("Could not record uncertain Coder task")
                return
            finally:
                with self._state_lock:
                    self._active.pop(task_id, None)

    def _launch_approved_devin(self, task: dict) -> None:
        from openjarvis.core.request_context import (
            CoderLaunchApproval,
            coder_launch_approval,
        )
        from openjarvis.core.types import ToolCall
        from openjarvis.tools._stubs import ToolExecutor
        from openjarvis.tools.devin_launch import DevinLaunchTool

        system = self._system
        launch = next(
            (
                tool for tool in getattr(system, "tools", [])
                if isinstance(tool, DevinLaunchTool)
                and getattr(tool, "_system", None) is system
            ),
            None,
        )
        if launch is None:
            self.queue.fail_unstarted_auto_launch(
                task["id"], "Agent Devin launch is unavailable; no session was started."
            )
            return
        security = getattr(getattr(system, "config", None), "security", None)
        executor = ToolExecutor(
            [launch],
            self._bus,
            interactive=True,
            confirm_callback=lambda prompt: True,
            confirm_tools=getattr(security, "confirm_tools", None),
            capability_policy=getattr(system, "capability_policy", None),
            agent_id=task["agent_id"],
            boundary_guard=getattr(system, "boundary_guard", None),
            rate_limiter=getattr(system, "rate_limiter", None),
        )
        approval = coder_launch_approval.set(
            CoderLaunchApproval(
                task["id"], task["devin_task_id"],
                self._state_lock, self._closed.is_set,
            )
        )
        try:
            result = executor.execute(ToolCall(
                id=f"coder_launch_{task['id']}",
                name="devin_launch",
                arguments=json.dumps({"task_id": task["devin_task_id"]}),
            ))
        finally:
            coder_launch_approval.reset(approval)
        if not result.success:
            if result.content.startswith("Tool 'devin_launch' timed out"):
                self.queue.mark_auto_launch_uncertain(
                    task["id"], "Agent Devin launch outcome is uncertain; inspect it."
                )
                executor.wait_for_timed_out_tools()
            else:
                self.queue.fail_unstarted_auto_launch(
                    task["id"], f"Agent Devin launch failed: {result.content}"
                )


def _prepared_devin_id(result: Any) -> str | None:
    from openjarvis.tools.devin_launch import _read_meta, _task_dir

    found: list[str] = []
    for tool_result in result.tool_results:
        if tool_result.tool_name != "devin_task" or not tool_result.success:
            continue
        arguments = tool_result.metadata.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                continue
        if not isinstance(arguments, dict) or arguments.get("action") != "prepare":
            continue
        task_id = str(tool_result.content).strip()
        directory = _task_dir(task_id)
        if directory is None or _read_meta(directory).get("id") != task_id:
            raise ValueError("The prepared Devin task could not be verified")
        found.append(task_id)
    if len(found) > 1:
        raise ValueError("Multiple Devin tasks were prepared for one request")
    return found[0] if found else None
