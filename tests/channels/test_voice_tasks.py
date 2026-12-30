import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openjarvis.channels.voice_tasks import VoiceTaskBoard
from openjarvis.core.events import EventBus, EventType

AGENT = "agent-uuid"


@pytest.mark.parametrize("supports_hotwords", [True, False])
def test_voice_agent_vocabulary_respects_backend_capability(supports_hotwords):
    from openjarvis.channels.voice import VoiceChannel

    class Backend:
        def __init__(self):
            self.supports_hotwords = supports_hotwords
            self.hotwords = None

        def transcribe(self, audio, *, format, language, hotwords=None):
            self.hotwords = hotwords
            return SimpleNamespace(text="Agent Coder")

    backend = Backend()
    channel = VoiceChannel.__new__(VoiceChannel)
    channel._tasks = MagicMock()
    channel._get_stt = lambda: backend
    channel._get_config = lambda: SimpleNamespace(
        speech=SimpleNamespace(language="en", hotwords="Custom, agent coder")
    )
    channel.configure_coder_tasks(MagicMock(), MagicMock())
    assert channel._transcribe([b"\x00\x00" * 160]) == "Agent Coder"
    if supports_hotwords:
        assert backend.hotwords == (
            "Custom, agent coder, Agent Wolf, Agent Sherlock, Agent Devin, Devin"
        )
    else:
        assert backend.hotwords == "Custom, agent coder"


@pytest.fixture
def bus():
    return EventBus()


@pytest.fixture
def board(bus):
    return VoiceTaskBoard(bus)


def _start(bus, tool, agent="orchestrator", **arguments):
    bus.publish(
        EventType.TOOL_CALL_START,
        {"tool": tool, "arguments": arguments, "agent": agent},
    )


def _end(bus, tool, agent="orchestrator", success=True, result="", **metadata):
    bus.publish(
        EventType.TOOL_CALL_END,
        {
            "tool": tool, "agent": agent, "success": success,
            "result": result, "metadata": metadata,
        },
    )


def _delegate(bus):
    _start(bus, "managed_agent", agent="orchestrator", task="Find papers")
    _end(bus, "managed_agent", agent_id=AGENT, agent_name="Sherlock")


def test_conversation_and_internal_tools_are_not_tasks(bus, board):
    board.begin("How are you?")
    _start(bus, "think")
    _end(bus, "think")
    board.end()
    _start(bus, "web_search", query="outside any voice turn")
    assert board.snapshot() == []


def test_web_search_lifecycle(bus, board):
    board.begin("Search the news")
    _start(bus, "web_search", query="news")
    assert board.snapshot()[0]["status"] == "running"
    _end(bus, "web_search", success=False, result="offline")
    _start(bus, "http_request", url="https://example.com/a?token=secret")
    _end(bus, "http_request")
    board.end()
    (task,) = board.snapshot()
    assert (task["request"], task["category"]) == ("Search the news", "web")
    assert task["status"] == "done"
    assert [s["status"] for s in task["steps"]] == ["failed", "done"]
    assert task["steps"][1]["detail"] == "https://example.com/a"


def test_managed_agent_is_followed_after_the_turn(bus, board):
    board.begin("Ask Sherlock")
    _delegate(bus)
    board.end()
    assert board.snapshot()[0]["status"] == "queued"

    bus.publish(EventType.AGENT_TICK_START, {"agent_id": AGENT})
    board.begin("Something else")
    _start(bus, "web_search", agent=AGENT, query="papers")
    board.end()
    (task,) = board.snapshot()
    assert (task["status"], task["category"]) == ("running", "web")
    assert task["steps"][0]["steps"][0]["detail"] == "papers"

    _end(bus, "web_search", agent=AGENT)
    bus.publish(EventType.AGENT_TICK_END, {"agent_id": AGENT, "result": "Found 3"})
    (task,) = board.snapshot()
    assert task["status"] == "done"
    assert task["steps"][0]["label"] == "Sherlock"
    assert task["steps"][0]["result"] == "Found 3"


def test_tick_finishing_before_the_tool_returns_is_linked(bus, board):
    board.begin("Ask Sherlock")
    _start(bus, "managed_agent", task="Find papers")
    bus.publish(EventType.AGENT_TICK_START, {"agent_id": AGENT})
    bus.publish(EventType.AGENT_TICK_ERROR, {"agent_id": AGENT, "error": "no engine"})
    _end(bus, "managed_agent", agent_id=AGENT, agent_name="Sherlock")
    board.end()
    (task,) = board.snapshot()
    assert task["status"] == "failed"
    assert task["steps"][0]["result"] == "no engine"


def test_busy_agent_keeps_the_new_task_queued(bus, board):
    bus.publish(EventType.AGENT_TICK_START, {"agent_id": AGENT})
    board.begin("Ask Sherlock")
    _delegate(bus)
    board.end()
    bus.publish(EventType.AGENT_TICK_END, {"agent_id": AGENT, "result": "older work"})
    assert board.snapshot()[0]["status"] == "queued"


def test_confirmation_is_visible_then_replaced_or_declined(bus, board):
    board.begin("Launch it")
    board.confirmation_started("Launch Devin?")
    assert board.snapshot()[0]["status"] == "waiting"
    board.confirmation_ended(True)
    _start(bus, "devin_launch", task_id="t1")
    assert [s["label"] for s in board.snapshot()[0]["steps"]] == ["devin launch"]
    board.end()

    board.begin("Launch another")
    board.confirmation_started("Launch Devin?")
    board.confirmation_ended(False)
    board.end()
    assert board.snapshot()[0]["status"] == "declined"


def test_devin_session_state_is_read_live(bus, board, tmp_path):
    (tmp_path / "status").write_text("running")
    (tmp_path / "pid").write_text(str(os.getpid()))
    board.begin("Launch it")
    _start(bus, "devin_launch", task_id="t1")
    _end(bus, "devin_launch", task_dir=str(tmp_path))
    board.end()
    assert board.snapshot()[0]["status"] == "running"
    assert board.snapshot()[0]["category"] == "coding"
    started = board.snapshot()[0]["updated_at"]
    assert board.snapshot()[0]["updated_at"] == started
    (tmp_path / "exit_code").write_text("0")
    assert board.snapshot()[0]["status"] == "done"
    assert board.snapshot()[0]["updated_at"] > started
    (tmp_path / "exit_code").write_text("1")
    assert board.snapshot()[0]["status"] == "failed"


def test_persistent_coder_tasks_survive_board_recreation_and_accept_actions(
    bus, tmp_path
):
    from types import SimpleNamespace

    from openjarvis.agents.coder_dispatcher import CoderDispatcher
    from openjarvis.agents.coder_queue import CoderQueue
    from openjarvis.agents.manager import AgentManager

    path = str(tmp_path / "agents.db")
    manager = AgentManager(path)
    agent = manager.create_agent("Coder")
    queue = CoderQueue(path)
    dispatcher = CoderDispatcher(queue, SimpleNamespace(), bus)
    try:
        task = queue.enqueue(agent["id"], "Write a script")
        board = VoiceTaskBoard(bus)
        board.configure_coder(dispatcher, manager)
        assert board.snapshot()[0]["id"] == task["id"]
        recreated = VoiceTaskBoard(None)
        recreated.configure_coder(dispatcher, manager)
        assert recreated.snapshot()[0]["status"] == "queued"
        assert recreated.coder_action(task["id"], "delete") == {"accepted": True}
        assert recreated.snapshot() == []
        with pytest.raises(ValueError, match="not found"):
            recreated.coder_action(task["id"], "delete")
    finally:
        queue.close()
        manager.close()
