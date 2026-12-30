import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

from openjarvis.agents.coder_queue import CoderQueue
from openjarvis.agents.manager import AgentManager
from openjarvis.core.request_context import CoderExecution, coder_execution
from openjarvis.core.types import ToolCall
from openjarvis.tools import devin_launch, devin_task
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec


def test_linked_cancelled_task_cannot_launch_devin(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare")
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
    try:
        result = tool.execute(task_id="task-1")
        assert not result.success
        run.assert_not_called()
    finally:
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
