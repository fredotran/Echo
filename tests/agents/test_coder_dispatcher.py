import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openjarvis.agents._stubs import AgentResult
from openjarvis.agents.coder_dispatcher import CoderDispatcher
from openjarvis.agents.coder_queue import CoderQueue
from openjarvis.agents.manager import AgentManager
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.request_context import VoiceTurn, voice_turn
from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tools._stubs import ToolExecutor
from openjarvis.tools.managed_agent import ManagedAgentTool


def _wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for task state")


def test_dispatcher_drains_fifo_without_waiting_for_scheduler(tmp_path):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    started = threading.Event()
    release = threading.Event()
    executions = []

    class Executor:
        def execute_coder_task(self, task, cancellation_requested):
            executions.append(task["id"])
            if len(executions) == 1:
                started.set()
                assert release.wait(2)
            return AgentResult(content="done"), None

    dispatcher = CoderDispatcher(queue, Executor(), EventBus())
    try:
        first = queue.enqueue(agent["id"], "First")
        dispatcher.wake(agent["id"])
        assert started.wait(2)
        second = queue.enqueue(agent["id"], "Second")
        dispatcher.wake(agent["id"])
        assert queue.get(second["id"])["status"] == "queued"
        release.set()
        _wait_for(lambda: queue.get(second["id"])["status"] == "completed")
        assert executions == [first["id"], second["id"]]
    finally:
        release.set()
        queue.close()
        manager.close()


def test_external_tick_end_wakes_queued_work(tmp_path):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    bus = EventBus()
    executor = SimpleNamespace(
        execute_coder_task=lambda task, cancellation_requested: (
            AgentResult(content="done"), None
        )
    )
    dispatcher = CoderDispatcher(queue, executor, bus)
    try:
        manager.start_tick(agent["id"])
        task = queue.enqueue(agent["id"], "Later")
        dispatcher.wake(agent["id"])
        manager.end_tick(agent["id"])
        bus.publish(EventType.AGENT_TICK_END, {"agent_id": agent["id"]})
        _wait_for(lambda: queue.get(task["id"])["status"] == "completed")
    finally:
        queue.close()
        manager.close()


def test_external_tick_failure_wakes_queued_work(tmp_path):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    bus = EventBus()
    executor = SimpleNamespace(
        execute_coder_task=lambda task, cancellation_requested: (
            AgentResult(content="done"), None
        )
    )
    dispatcher = CoderDispatcher(queue, executor, bus)
    try:
        manager.start_tick(agent["id"])
        task = queue.enqueue(agent["id"], "Later")
        dispatcher.wake(agent["id"])
        _wait_for(lambda: dispatcher._workers == 0)
        manager.end_tick(agent["id"])
        manager.update_agent(agent["id"], status="error")
        bus.publish(EventType.AGENT_TICK_ERROR, {"agent_id": agent["id"]})
        _wait_for(lambda: queue.get(task["id"])["status"] == "completed")
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_cancel_before_automatic_launch_wakes_next_task(tmp_path, monkeypatch):
    from openjarvis.agents import devin_cancel
    from openjarvis.tools import devin_launch

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    task = queue.enqueue(agent["id"], "First", auto_launch_devin=True)
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    later = queue.enqueue(agent["id"], "Next")
    directory = tmp_path / "devin-1"
    directory.mkdir()
    (directory / "meta.json").write_text('{"id":"devin-1"}')
    (directory / "status").write_text("prepared")
    monkeypatch.setattr(devin_launch, "_TASKS_ROOT", tmp_path)
    stop = MagicMock()
    monkeypatch.setattr(devin_cancel, "stop_devin_scope", stop)
    dispatcher = CoderDispatcher(
        queue,
        SimpleNamespace(execute_coder_task=lambda task, cancellation: (
            AgentResult(content="done"), None
        )),
        None,
    )
    try:
        dispatcher.cancel(task["id"])
        _wait_for(lambda: queue.get(later["id"])["status"] == "completed")
        assert queue.get(task["id"])["status"] == "cancelled"
        stop.assert_called_once_with("devin-1", allow_absent=True)
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_voice_delegation_requires_approval_and_propagates_identity(
    tmp_path, monkeypatch
):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    bus = EventBus()
    executor = SimpleNamespace(
        execute_coder_task=lambda task, cancellation_requested: (
            AgentResult(content="done"), None
        ),
        _confirm_callback=None,
    )
    tool = ManagedAgentTool()
    tool.bind_system(
        SimpleNamespace(
            agent_manager=manager, agent_executor=executor, bus=bus, config=None
        )
    )
    call = ToolCall(
        id="call-1",
        name="managed_agent",
        arguments='{"action":"run","agent":"Agent Coder","task":"Write a script"}',
    )
    token = voice_turn.set(VoiceTurn(message_id="turn-1"))
    try:
        direct = tool.execute(action="run", agent="Coder", task="Write a script")
        assert not direct.success
        denied = ToolExecutor(
            [tool], interactive=True, confirm_callback=lambda prompt: False
        ).execute(call)
        assert not denied.success
        assert tool._coder_dispatcher.queue.list(agent["id"]) == []
        with monkeypatch.context() as patch:
            patch.setattr(tool, "confirmation_prompt", lambda **params: "Continue?")
            incomplete = ToolExecutor(
                [tool], interactive=True, confirm_callback=lambda prompt: True
            ).execute(call)
            assert not incomplete.success
            assert tool._coder_dispatcher.queue.list(agent["id"]) == []
        approved = ToolExecutor(
            [tool], interactive=True, confirm_callback=lambda prompt: True
        ).execute(call)
        assert approved.success
        task_id = approved.metadata["coder_task_id"]
        _wait_for(
            lambda: tool._coder_dispatcher.queue.get(task_id)["status"] == "failed"
        )
        task = tool._coder_dispatcher.queue.get(task_id)
        assert task["request_key"] == "turn-1:call-1"
        assert "did not prepare" in task["result"]
        assert manager.get_pending_messages(agent["id"]) == []
    finally:
        voice_turn.reset(token)
        tool._coder_dispatcher.queue.close()
        manager.close()


def test_managed_agent_prefix_and_ambiguous_names(tmp_path):
    manager = AgentManager(str(tmp_path / "agents.db"))
    coder = manager.create_agent("Coder")
    wolf = manager.create_agent("Wolf")
    sherlock = manager.create_agent("Sherlock")
    manager.create_agent("Code Reviewer")
    try:
        resolve = ManagedAgentTool._resolve_agent
        assert resolve(manager, coder["id"])["id"] == coder["id"]
        assert resolve(manager, "aGeNt CoDeR")["id"] == coder["id"]
        assert resolve(manager, "Agent Wolf")["id"] == wolf["id"]
        assert resolve(manager, "agent sherlock")["id"] == sherlock["id"]
        assert resolve(manager, "code") is None
        assert resolve(manager, "Agent Code") is None
        manager.create_agent("Coder")
        assert resolve(manager, "Agent Coder") is None
    finally:
        manager.close()


@pytest.mark.parametrize("mode", ["structured", "function_calling"])
def test_wired_voice_lists_coder_tasks_without_delegating(tmp_path, mode):
    from openjarvis.agents.orchestrator import OrchestratorAgent
    from openjarvis.core.config import JarvisConfig
    from openjarvis.sessions.session import SessionStore
    from openjarvis.system import JarvisSystem

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    coder = manager.create_agent("Coder")
    queue = CoderQueue(path)
    task = queue.enqueue(coder["id"], "Review the example")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    tool._coder_dispatcher = SimpleNamespace(queue=queue)
    engine = MagicMock()
    engine.generate.return_value = {"content": "Ordinary answer"}
    agent = OrchestratorAgent(engine, "test", tools=[tool], mode=mode)
    system = JarvisSystem(
        config=JarvisConfig(), bus=EventBus(), engine=engine, engine_key="mock",
        model="mock", agent_name="orchestrator"
    )
    system.session_store = SessionStore(db_path=tmp_path / "sessions.db")
    system.ask = lambda query, **kwargs: {"content": agent.run(query).content}
    handlers = []
    bridge = SimpleNamespace(on_message=handlers.append, send=MagicMock())
    system.wire_channel(bridge)
    try:
        for index, content in enumerate(
            ("Show me the tasks for Agent Coder.", "hello")
        ):
            handlers[0](SimpleNamespace(
                channel="voice", conversation_id="chat", sender="user",
                message_id=f"turn-{index}", content=content
            ))
        listed, conversation = [call.args[1] for call in bridge.send.call_args_list]
        assert task["id"] in listed
        assert "Review the example" in listed
        assert conversation == "Ordinary answer"
        assert len(queue.list(coder["id"])) == 1
        assert engine.generate.call_count == 1
    finally:
        queue.close()
        manager.close()
        system.session_store.close()


def test_voice_list_respects_governance_and_does_not_match_mutations(tmp_path):
    from openjarvis.agents.orchestrator import OrchestratorAgent

    manager = AgentManager(str(tmp_path / "agents.db"))
    manager.create_agent("Coder")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    engine = MagicMock()
    agent = OrchestratorAgent(
        engine, "test", tools=[tool], before_tool_call=lambda name, args: False
    )
    token = voice_turn.set(VoiceTurn(message_id="turn-list"))
    try:
        result = agent.run("List Agent Coder's tasks")
        assert not result.tool_results[0].success
        assert "[Governance]" in result.content
        engine.generate.assert_not_called()
        confirmation_agent = OrchestratorAgent(
            engine, "test", tools=[tool], interactive=True,
            confirm_callback=lambda prompt: False, confirm_tools=["managed_agent"]
        )
        refused = confirmation_agent.run("List Agent Coder's tasks")
        assert not refused.tool_results[0].success
        for text in (
            "delete Agent Coder's tasks",
            "list Agent Coder's tasks and delete them",
            "don't list Agent Coder's tasks",
            "ask Agent Coder to list tasks",
        ):
            assert not agent._is_coder_list_request(text)
    finally:
        voice_turn.reset(token)
        manager.close()


def test_voice_list_limit_and_coder_mutation_confirmation(tmp_path):
    manager = AgentManager(str(tmp_path / "agents.db"))
    coder = manager.create_agent("Coder")
    queue = CoderQueue(str(tmp_path / "agents.db"))
    for index in range(21):
        queue.enqueue(coder["id"], f"Task {index}")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    tool._coder_dispatcher = SimpleNamespace(queue=queue)
    token = voice_turn.set(VoiceTurn(message_id="turn-list"))
    try:
        result = tool.execute(action="list", agent="Agent Coder")
        assert result.success
        assert result.content.startswith("Showing the most recent 20 of 21 tasks:")
        assert "Task 0\n" not in result.content
        target = queue.list(coder["id"])[-1]
        refused = ToolExecutor([tool]).execute(ToolCall(
            id="delete", name="managed_agent",
            arguments=(
                '{"action":"delete","agent":"Agent Coder","task_id":"'
                + target["id"] + '"}'
            ),
        ))
        assert not refused.success
        assert queue.get(target["id"])["deleted_at"] is None
    finally:
        voice_turn.reset(token)
        queue.close()
        manager.close()


def test_other_managed_agents_keep_voice_confirmation_policy(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    manager.create_agent("Sherlock")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    monkeypatch.setattr(
        tool, "_run",
        lambda manager, agent, task, **kwargs: ToolResult(
            tool_name="managed_agent", content="ok"
        ),
    )
    token = voice_turn.set(VoiceTurn(message_id="turn-1"))
    try:
        result = ToolExecutor([tool]).execute(ToolCall(
            id="call-1", name="managed_agent",
            arguments='{"agent":"Sherlock","action":"run","task":"Research"}',
        ))
        assert result.success
    finally:
        voice_turn.reset(token)
        manager.close()


def test_wired_voice_returns_to_conversation_after_delegation(tmp_path):
    from unittest.mock import MagicMock

    from openjarvis.core.config import JarvisConfig
    from openjarvis.sessions.session import SessionStore
    from openjarvis.system import JarvisSystem

    manager = AgentManager(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    bus = EventBus()
    executor = SimpleNamespace(
        execute_coder_task=lambda task, cancellation_requested: (
            AgentResult(content="done"), None
        )
    )
    tool = ManagedAgentTool()
    tool.bind_system(SimpleNamespace(
        agent_manager=manager, agent_executor=executor, bus=bus, config=None
    ))
    system = JarvisSystem(
        config=JarvisConfig(), bus=bus, engine=MagicMock(), engine_key="mock",
        model="mock", agent_name="orchestrator"
    )
    system.session_store = SessionStore(db_path=tmp_path / "sessions.db")
    handlers = []
    bridge = SimpleNamespace(
        on_message=handlers.append, send=MagicMock(), confirm_callback=lambda _: True
    )

    def ask(query, **kwargs):
        if query == "delegate":
            result = ToolExecutor(
                [tool], interactive=True, confirm_callback=kwargs["confirm_callback"]
            ).execute(ToolCall(
                id="call-1", name="managed_agent",
                arguments='{"agent":"Coder","action":"run","task":"Write a script"}',
            ))
            assert result.success
            return {"content": "Queued"}
        return {"content": "Ordinary answer"}

    system.ask = ask
    system.wire_channel(bridge)
    try:
        for index, content in enumerate(("delegate", "hello")):
            handlers[0](SimpleNamespace(
                channel="voice", conversation_id="chat", sender="user",
                message_id=f"turn-{index}", content=content
            ))
        assert [call.args[1] for call in bridge.send.call_args_list] == [
            "Queued", "Ordinary answer"
        ]
        assert len(tool._coder_dispatcher.queue.list(agent["id"])) == 1
        assert voice_turn.get() is None
    finally:
        tool.close()
        _wait_for(lambda: tool._coder_dispatcher._queue_closed)
        manager.close()
        system.session_store.close()


def test_delete_running_task_waits_for_cooperative_worker(tmp_path):
    from openjarvis.agents.errors import AgentTickCancelled

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    started = threading.Event()
    release = threading.Event()

    class Executor:
        def execute_coder_task(self, task, cancellation_requested):
            started.set()
            assert release.wait(2)
            assert cancellation_requested()
            return None, AgentTickCancelled("cancelled")

    dispatcher = CoderDispatcher(queue, Executor(), EventBus())
    try:
        task = queue.enqueue(agent["id"], "Work")
        dispatcher.wake(agent["id"])
        assert started.wait(2)
        assert dispatcher.cancel(task["id"], delete=True)["deleted_at"] is None
        assert queue.get(task["id"])["status"] == "cancel_requested"
        release.set()
        _wait_for(lambda: queue.get(task["id"])["deleted_at"] is not None)
        assert queue.get(task["id"])["status"] == "cancelled"
    finally:
        release.set()
        queue.close()
        manager.close()


def test_linked_devin_cancellation_keeps_task_if_stop_is_uncertain(
    tmp_path, monkeypatch
):
    from openjarvis.agents import devin_cancel
    from openjarvis.tools import devin_launch

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), EventBus())
    devin_dir = tmp_path / "devin-1"
    devin_dir.mkdir()
    monkeypatch.setattr(devin_launch, "_task_dir", lambda task_id: devin_dir)
    monkeypatch.setattr(devin_launch, "_read_meta", lambda directory: {"id": "devin-1"})
    monkeypatch.setattr(devin_launch, "live_status", lambda directory: "running")

    def cannot_stop(task_id, *, allow_absent=False):
        raise RuntimeError("Still running")

    monkeypatch.setattr(devin_cancel, "stop_devin_scope", cannot_stop)
    try:
        task = queue.enqueue(agent["id"], "Work")
        claim = queue.claim_next(agent["id"])
        queue.finish(
            task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1"
        )
        dispatcher.cancel(task["id"], delete=True)
        _wait_for(lambda: bool(queue.get(task["id"])["cancel_error"]))
        current = queue.get(task["id"])
        assert current["devin_cancel_requested"] == 1
        assert current["deleted_at"] is None
        assert "Still running" in current["cancel_error"]
    finally:
        queue.close()
        manager.close()


def test_missing_scope_after_crashed_launcher_does_not_confirm_deletion(
    tmp_path, monkeypatch
):
    from openjarvis.agents import devin_cancel
    from openjarvis.tools import devin_launch

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), EventBus())
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    monkeypatch.setattr(devin_launch, "_task_dir", lambda task_id: tmp_path)
    monkeypatch.setattr(devin_launch, "_read_meta", lambda directory: {"id": "devin-1"})
    monkeypatch.setattr(devin_launch, "live_status", lambda directory: "crashed")
    monkeypatch.setattr(
        devin_cancel, "_scope_state",
        lambda unit: {"LoadState": "not-found", "ActiveState": "inactive"},
    )
    try:
        dispatcher.cancel(task["id"], delete=True)
        _wait_for(lambda: bool(queue.get(task["id"])["cancel_error"]))
        assert queue.get(task["id"])["deleted_at"] is None
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_voice_and_overlay_report_linked_devin_live_state(tmp_path, monkeypatch):
    from openjarvis.channels.voice_tasks import VoiceTaskBoard
    from openjarvis.tools import devin_launch

    manager = AgentManager(str(tmp_path / "agents.db"))
    queue = CoderQueue(str(tmp_path / "agents.db"))
    agent = manager.create_agent("Coder")
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    task = queue.finish(
        task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1"
    )
    monkeypatch.setattr(devin_launch, "_task_dir", lambda task_id: tmp_path)
    monkeypatch.setattr(devin_launch, "_read_meta", lambda directory: {"id": "devin-1"})
    monkeypatch.setattr(devin_launch, "live_status", lambda directory: "running")
    try:
        assert ": running;" in ManagedAgentTool._coder_task_summary(task)
        view = VoiceTaskBoard._coder_task_view(task)
        assert view["status"] == "running"
        assert view["coder_has_devin"]
    finally:
        queue.close()
        manager.close()


def test_resolving_launch_requires_stopped_scope(tmp_path, monkeypatch):
    import pytest

    from openjarvis.agents import devin_cancel
    from openjarvis.tools import devin_launch

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), EventBus())
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    queue.begin_devin_launch("devin-1")
    queue.mark_devin_launch_uncertain(task["id"])
    monkeypatch.setattr(devin_launch, "_task_dir", lambda task_id: tmp_path)
    monkeypatch.setattr(devin_launch, "_read_meta", lambda directory: {"id": "devin-1"})
    monkeypatch.setattr(devin_launch, "live_status", lambda directory: "running")
    try:
        with pytest.raises(ValueError, match="launcher is still running"):
            dispatcher.resolve(task["id"])
        monkeypatch.setattr(devin_launch, "live_status", lambda directory: "prepared")

        def active_scope(task_id):
            raise RuntimeError("The linked Devin scope is not confirmed stopped")

        monkeypatch.setattr(devin_cancel, "verify_devin_scope_stopped", active_scope)
        with pytest.raises(ValueError, match="not confirmed"):
            dispatcher.resolve(task["id"])
        assert queue.get(task["id"])["devin_launching"]
        monkeypatch.setattr(devin_cancel, "verify_devin_scope_stopped", lambda _: None)
        resolved = dispatcher.resolve(task["id"])
        assert resolved["status"] == "failed"
        assert not resolved["devin_launching"]
        assert "outcome remains unknown" in resolved["result"]
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_uncertain_launch_cancellation_checks_scope(tmp_path, monkeypatch):
    from openjarvis.agents import devin_cancel
    from openjarvis.tools import devin_launch

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), EventBus())
    task = queue.enqueue(agent["id"], "Prepare")
    claim = queue.claim_next(agent["id"])
    queue.finish(task["id"], claim["claim_token"], "prepared", devin_task_id="devin-1")
    queue.begin_devin_launch("devin-1")
    queue.mark_devin_launch_uncertain(task["id"])
    monkeypatch.setattr(devin_launch, "_task_dir", lambda task_id: tmp_path)
    monkeypatch.setattr(devin_launch, "_read_meta", lambda directory: {"id": "devin-1"})
    monkeypatch.setattr(devin_launch, "live_status", lambda directory: "running")
    stopped = []
    monkeypatch.setattr(
        devin_cancel, "stop_devin_scope", lambda task_id: stopped.append(task_id)
    )
    try:
        dispatcher.cancel(task["id"])
        _wait_for(lambda: queue.get(task["id"])["status"] == "cancelled")
        current = queue.get(task["id"])
        assert stopped == ["devin-1"]
        assert not current["devin_launching"]
        assert not current["devin_launch_uncertain"]
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_voice_resolution_requires_explicit_confirmation(tmp_path, monkeypatch):
    from openjarvis.agents import coder_queue

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), EventBus())
    task = queue.enqueue(agent["id"], "Work")
    claim = queue.claim_next(agent["id"])
    queue.interrupt(task["id"], claim["claim_token"], "Unknown outcome")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    tool._coder_dispatcher = dispatcher
    monkeypatch.setattr(coder_queue, "_process_start", lambda pid: None)
    call = ToolCall(
        id="resolve", name="managed_agent",
        arguments=(
            '{"action":"resolve","agent":"Coder",'
            f'"task_id":"{task["id"]}"' + "}"
        ),
    )
    prompts = []
    token = voice_turn.set(VoiceTurn(message_id="turn-1"))
    try:
        denied = ToolExecutor(
            [tool], interactive=True,
            confirm_callback=lambda prompt: prompts.append(prompt) or False,
        ).execute(call)
        assert not denied.success
        assert queue.get(task["id"])["status"] == "interrupted"
        assert "verified" in prompts[0]
        approved = ToolExecutor(
            [tool], interactive=True, confirm_callback=lambda _: True
        ).execute(call)
        assert approved.success
        assert queue.get(task["id"])["status"] == "failed"
    finally:
        voice_turn.reset(token)
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_resolution_wakes_next_queued_task_without_replaying_interrupted(tmp_path):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    runs = []
    executor = SimpleNamespace(
        execute_coder_task=lambda task, cancellation_requested: (
            runs.append(task["id"]) or AgentResult(content="done"), None
        )
    )
    dispatcher = CoderDispatcher(queue, executor, EventBus())
    try:
        first = queue.enqueue(agent["id"], "Interrupted")
        second = queue.enqueue(agent["id"], "Next")
        claim = queue.claim_next(agent["id"])
        queue.interrupt(first["id"], claim["claim_token"], "Unknown outcome")
        with queue._transaction() as conn:
            conn.execute(
                "UPDATE coder_queue SET owner_pid = ?, owner_start = ? WHERE id = ?",
                (999999999, "old", first["id"]),
            )
        dispatcher.resolve(first["id"])
        _wait_for(lambda: queue.get(second["id"])["status"] == "completed")
        assert runs == [second["id"]]
        assert queue.get(first["id"])["status"] == "failed"
    finally:
        dispatcher.close()
        _wait_for(lambda: dispatcher._queue_closed)
        manager.close()


def test_shutdown_marks_active_work_interrupted_and_stops_new_work(tmp_path):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    started = threading.Event()
    release = threading.Event()

    class Executor:
        def execute_coder_task(self, task, cancellation_requested):
            started.set()
            assert release.wait(2)
            assert cancellation_requested()
            return AgentResult(content="late"), None

    dispatcher = CoderDispatcher(queue, Executor(), EventBus())
    observer = CoderQueue(path)
    try:
        task = queue.enqueue(agent["id"], "Work")
        dispatcher.wake(agent["id"])
        assert started.wait(2)
        dispatcher.close()
        assert observer.get(task["id"])["status"] == "interrupted"
        release.set()
        _wait_for(lambda: dispatcher._queue_closed)
        assert observer.get(task["id"])["status"] == "interrupted"
    finally:
        release.set()
        dispatcher.close()
        observer.close()
        manager.close()


def test_shutdown_does_not_close_queue_while_interrupt_is_in_progress(
    tmp_path, monkeypatch
):
    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    observer = CoderQueue(path)
    started = threading.Event()
    release_worker = threading.Event()
    interrupt_started = threading.Event()
    release_interrupt = threading.Event()

    class Executor:
        def execute_coder_task(self, task, cancellation_requested):
            started.set()
            assert release_worker.wait(2)
            return AgentResult(content="done"), None

    dispatcher = CoderDispatcher(queue, Executor(), EventBus())
    original_interrupt = queue.interrupt

    def interrupt(*args):
        interrupt_started.set()
        assert release_interrupt.wait(2)
        return original_interrupt(*args)

    monkeypatch.setattr(queue, "interrupt", interrupt)
    closer = None
    try:
        task = queue.enqueue(agent["id"], "Work")
        dispatcher.wake(agent["id"])
        assert started.wait(2)
        closer = threading.Thread(target=dispatcher.close)
        closer.start()
        assert interrupt_started.wait(2)
        release_worker.set()
        _wait_for(lambda: observer.get(task["id"])["status"] == "completed")
        assert not dispatcher._queue_closed
        release_interrupt.set()
        closer.join(timeout=2)
        assert not closer.is_alive()
        _wait_for(lambda: dispatcher._queue_closed)
    finally:
        release_worker.set()
        release_interrupt.set()
        if closer is not None:
            closer.join(timeout=2)
        dispatcher.close()
        observer.close()
        manager.close()
