import json
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openjarvis.agents._stubs import AgentResult
from openjarvis.agents.coder_queue import CoderQueue
from openjarvis.agents.manager import AgentManager
from openjarvis.core.events import EventBus
from openjarvis.core.request_context import (
    CoderExecution,
    CoderLaunchApproval,
    VoiceTurn,
    coder_execution,
    coder_launch_approval,
    voice_turn,
)
from openjarvis.core.types import ToolCall
from openjarvis.tools import devin_launch, devin_task
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec
from openjarvis.tools.managed_agent import ManagedAgentTool


def _wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for task state")


@pytest.mark.parametrize(
    "mode", ["allowed", "denied", "prepare-only", "launch-error", "launch-timeout"]
)
def test_one_voice_confirmation_prepares_and_launches_linked_devin(
    tmp_path, monkeypatch, mode
):
    manager = AgentManager(str(tmp_path / "agents.db"))
    coder = manager.create_agent("Coder")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_task, "_DEVIN_TASK", str(wrapper))
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    prepare = devin_task.DevinTaskTool()

    def prepare_task(args):
        directory = tmp_path / "devin-1"
        directory.mkdir()
        (directory / "meta.json").write_text('{"id":"devin-1"}')
        (directory / "status").write_text("prepared")
        return SimpleNamespace(stdout="devin-1", stderr="", returncode=0)

    monkeypatch.setattr(prepare, "_run", prepare_task)
    launch_run = MagicMock(
        return_value=SimpleNamespace(
            stdout="" if mode == "launch-error" else "Started",
            stderr="launcher failed" if mode == "launch-error" else "",
            returncode=1 if mode == "launch-error" else 0,
        ),
        side_effect=(
            subprocess.TimeoutExpired("devin-task", 1)
            if mode == "launch-timeout" else None
        ),
    )
    monkeypatch.setattr(devin_launch.subprocess, "run", launch_run)

    def execute_coder_task(task, cancellation_requested):
        result = ToolExecutor([prepare]).execute(ToolCall(
            id="prepare", name="devin_task",
            arguments=json.dumps({
                "action": "prepare", "repo": str(tmp_path),
                "brief_text": "Implement the request",
            }),
        ))
        assert result.success
        return AgentResult(content="Prepared", tool_results=[result]), None

    bus = EventBus()
    executor = SimpleNamespace(execute_coder_task=execute_coder_task)
    managed = ManagedAgentTool()
    launch = devin_launch.DevinLaunchTool()
    system = SimpleNamespace(
        agent_manager=manager, agent_executor=executor, bus=bus,
        config=SimpleNamespace(security=SimpleNamespace(
            enforce_tool_confirmation=True, confirm_tools=["devin_launch"]
        )),
        tools=[managed, launch],
        capability_policy=SimpleNamespace(check=lambda *args: mode != "denied"),
        rate_limiter=None, boundary_guard=None,
    )
    managed.bind_system(system)
    assert launch._system is system
    prompts = []
    token = voice_turn.set(VoiceTurn("turn-1"))
    try:
        result = ToolExecutor(
            [managed], interactive=True,
            confirm_callback=lambda prompt: prompts.append(prompt) or True,
        ).execute(ToolCall(
            id="delegate", name="managed_agent",
            arguments=json.dumps({
                "action": "run", "agent": "Agent Coder", "task": "Write a script",
                "launch_devin": mode != "prepare-only",
            }),
        ))
        assert result.success
        task_id = result.metadata["coder_task_id"]
        if mode == "allowed":
            _wait_for(lambda: launch_run.call_count == 1)
            _wait_for(lambda: not managed._coder_dispatcher.queue.get(
                task_id
            )["devin_launching"])
        elif mode in ("denied", "launch-error"):
            _wait_for(lambda: managed._coder_dispatcher.queue.get(
                task_id
            )["status"] == "failed")
        elif mode == "launch-timeout":
            _wait_for(lambda: managed._coder_dispatcher.queue.get(
                task_id
            )["devin_launch_uncertain"])
        else:
            _wait_for(lambda: managed._coder_dispatcher.queue.get(
                task_id
            )["status"] == "prepared")
        task = managed._coder_dispatcher.queue.get(task_id)
        assert task["devin_task_id"] == "devin-1"
        assert task["auto_launch_devin"] == 0
        assert len(prompts) == 1
        if mode == "prepare-only":
            assert "without starting Agent Devin" in prompts[0]
        else:
            assert "bypass permission mode" in prompts[0]
            assert "full autonomy" in prompts[0]
        if mode in ("allowed", "launch-error", "launch-timeout"):
            assert launch_run.call_args.args[0] == [str(wrapper), "start", "devin-1"]
        else:
            launch_run.assert_not_called()
            if mode == "denied":
                assert "denied" in task["result"].lower()
        if mode == "launch-error":
            assert "launcher failed" in task["result"]
        if mode == "launch-timeout":
            assert task["devin_launching"]
        assert len(managed._coder_dispatcher.queue.list(coder["id"])) == 1
    finally:
        voice_turn.reset(token)
        managed.close()
        _wait_for(lambda: managed._coder_dispatcher._queue_closed)
        manager.close()


def test_preapproval_cannot_launch_another_or_unapproved_task(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Work")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="task-1")
    task_dir = tmp_path / "task-1"
    task_dir.mkdir()
    (task_dir / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    run = MagicMock()
    monkeypatch.setattr(devin_launch.subprocess, "run", run)
    tool = devin_launch.DevinLaunchTool()
    tool.bind_system(SimpleNamespace(agent_manager=manager, tools=[]))
    token = coder_launch_approval.set(CoderLaunchApproval(task["id"], "task-1"))
    try:
        assert not tool.execute(task_id="task-1").success
        run.assert_not_called()
    finally:
        coder_launch_approval.reset(token)
        queue.close()
        manager.close()


def test_preapproved_launch_stops_before_start_when_dispatcher_is_stopping(
    tmp_path, monkeypatch
):
    import threading

    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Work", auto_launch_devin=True)
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="task-1")
    directory = tmp_path / "task-1"
    directory.mkdir()
    (directory / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    run = MagicMock()
    monkeypatch.setattr(devin_launch.subprocess, "run", run)
    tool = devin_launch.DevinLaunchTool()
    tool.bind_system(SimpleNamespace(agent_manager=manager, tools=[]))
    token = coder_launch_approval.set(CoderLaunchApproval(
        task["id"], "task-1", threading.Lock(), lambda: True
    ))
    try:
        assert not tool.execute(task_id="task-1").success
        run.assert_not_called()
        assert not queue.get(task["id"])["devin_launching"]
    finally:
        coder_launch_approval.reset(token)
        queue.close()
        manager.close()


def test_manual_launch_completion_wakes_the_waiting_coder_queue(tmp_path, monkeypatch):
    import threading

    from openjarvis.agents.coder_dispatcher import CoderDispatcher

    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="task-1")
    later = queue.enqueue(agent["id"], "Next")
    directory = tmp_path / "task-1"
    directory.mkdir()
    (directory / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    started, release = threading.Event(), threading.Event()

    def run(*args, **kwargs):
        started.set()
        assert release.wait(2)
        return SimpleNamespace(stdout="Started", stderr="", returncode=0)

    monkeypatch.setattr(devin_launch.subprocess, "run", run)
    dispatcher = CoderDispatcher(
        queue,
        SimpleNamespace(execute_coder_task=lambda task, cancellation: (
            AgentResult(content="done"), None
        )),
        None,
    )
    tool = devin_launch.DevinLaunchTool()
    tool.bind_system(SimpleNamespace(
        agent_manager=manager, tools=[SimpleNamespace(_coder_dispatcher=dispatcher)]
    ))
    result = []
    thread = threading.Thread(
        target=lambda: result.append(tool.execute(task_id="task-1"))
    )
    try:
        thread.start()
        assert started.wait(2)
        dispatcher.wake(agent["id"])
        _wait_for(lambda: dispatcher._workers == 0)
        assert queue.get(later["id"])["status"] == "queued"
        release.set()
        thread.join(timeout=2)
        assert result and result[0].success
        _wait_for(lambda: queue.get(later["id"])["status"] == "completed")
    finally:
        release.set()
        thread.join(timeout=2)
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_linked_cancelled_task_cannot_launch_devin(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare", auto_launch_devin=True)
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="task-1")
    queue.request_cancel(task["id"])
    queue.settle_devin_cancel(task["id"])
    task_dir = tmp_path / "task-1"
    task_dir.mkdir()
    (task_dir / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    run = MagicMock()
    monkeypatch.setattr(devin_launch.subprocess, "run", run)
    tool = devin_launch.DevinLaunchTool()
    tool.bind_system(SimpleNamespace(agent_manager=manager, tools=[]))
    approval = coder_launch_approval.set(CoderLaunchApproval(task["id"], "task-1"))
    try:
        result = tool.execute(task_id="task-1")
        assert not result.success
        run.assert_not_called()
    finally:
        coder_launch_approval.reset(approval)
        queue.close()
        manager.close()


def test_prepare_links_even_if_cancelled_during_tool_execution(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_task, "_DEVIN_TASK", str(wrapper))
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    tool = devin_task.DevinTaskTool()

    def prepare(args):
        directory = tmp_path / "task-1"
        directory.mkdir()
        (directory / "meta.json").write_text('{"id":"task-1"}')
        queue.request_delete(task["id"])
        return SimpleNamespace(stdout="task-1\n", stderr="", returncode=0)

    monkeypatch.setattr(tool, "_run", prepare)
    context = CoderExecution(
        link_devin=lambda devin_id: queue.link_devin(
            task["id"], claim["claim_token"], devin_id
        ),
        mark_uncertain=lambda reason: queue.interrupt(
            task["id"], claim["claim_token"], reason
        ),
    )
    token = coder_execution.set(context)
    try:
        result = ToolExecutor([tool]).execute(ToolCall(
            id="prepare-1",
            name="devin_task",
            arguments=f'{{"action":"prepare","repo":"{tmp_path}","brief_text":"work"}}',
        ))
        assert result.success
        finished = queue.finish(task["id"], claim["claim_token"], "cancelled")
        assert finished["devin_task_id"] == "task-1"
        assert finished["devin_cancel_requested"] == 1
        assert finished["deleted_at"] is None
    finally:
        coder_execution.reset(token)
        queue.close()
        manager.close()


def test_unbound_launch_refuses_to_bypass_queue(tmp_path, monkeypatch):
    task_dir = tmp_path / "task-1"
    task_dir.mkdir()
    (task_dir / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    run = MagicMock()
    monkeypatch.setattr(devin_launch.subprocess, "run", run)
    result = devin_launch.DevinLaunchTool().execute(task_id="task-1")
    assert not result.success
    run.assert_not_called()


def test_timed_out_launch_is_marked_uncertain(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="task-1")
    task_dir = tmp_path / "task-1"
    task_dir.mkdir()
    (task_dir / "status").write_text("prepared")
    wrapper = tmp_path / "devin-task"
    wrapper.touch()
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    monkeypatch.setattr(devin_launch, "_DEVIN_TASK", str(wrapper))
    monkeypatch.setattr(
        devin_launch.subprocess, "run",
        MagicMock(side_effect=subprocess.TimeoutExpired("devin-task", 1)),
    )
    tool = devin_launch.DevinLaunchTool()
    tool.bind_system(SimpleNamespace(agent_manager=manager, tools=[]))
    try:
        result = tool.execute(task_id="task-1")
        assert not result.success
        current = queue.get(task["id"])
        assert current["devin_launching"]
        assert current["devin_launch_uncertain"]
    finally:
        queue.close()
        manager.close()


def test_queued_coder_refuses_untracked_shell_execution():
    class Shell(BaseTool):
        tool_id = "shell_exec"

        @property
        def spec(self):
            return ToolSpec(name="shell_exec", description="", parameters={})

        def execute(self, **params):
            raise AssertionError("Shell must not run")

    token = coder_execution.set(CoderExecution(lambda _: None, lambda _: None))
    try:
        result = ToolExecutor([Shell()]).execute(
            ToolCall(id="shell", name="shell_exec", arguments="{}")
        )
        assert not result.success
        assert "devin_task" in result.content
    finally:
        coder_execution.reset(token)


def test_filtered_orchestrator_tools_reuse_bound_instances():
    from openjarvis.system.orchestrator import QueryOrchestrator

    launch = devin_launch.DevinLaunchTool()
    managed = SimpleNamespace(tool_id="managed_agent")
    system = SimpleNamespace(tools=[launch, managed], memory_backend=None)
    tools = QueryOrchestrator(system)._build_tools(["managed_agent", "devin_launch"])
    assert tools == [managed, launch]
