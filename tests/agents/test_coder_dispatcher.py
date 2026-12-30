import threading
import time
from types import SimpleNamespace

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


def test_voice_delegation_requires_approval_and_propagates_identity(tmp_path):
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
        arguments='{"action":"run","agent":"Coder","task":"Write a script"}',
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
        approved = ToolExecutor(
            [tool], interactive=True, confirm_callback=lambda prompt: True
        ).execute(call)
        assert approved.success
        task_id = approved.metadata["coder_task_id"]
        _wait_for(
            lambda: tool._coder_dispatcher.queue.get(task_id)["status"] == "completed"
        )
        task = tool._coder_dispatcher.queue.get(task_id)
        assert task["request_key"] == "turn-1:call-1"
        assert manager.get_pending_messages(agent["id"]) == []
    finally:
        voice_turn.reset(token)
        tool._coder_dispatcher.queue.close()
        manager.close()


def test_other_managed_agents_keep_voice_confirmation_policy(tmp_path, monkeypatch):
    manager = AgentManager(str(tmp_path / "agents.db"))
    manager.create_agent("Sherlock")
    tool = ManagedAgentTool()
    tool._system = SimpleNamespace(agent_manager=manager)
    monkeypatch.setattr(
        tool, "_run",
        lambda manager, agent, task: ToolResult(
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
