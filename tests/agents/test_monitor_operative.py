"""Tests for MonitorOperativeAgent."""

from unittest.mock import MagicMock

import pytest

from openjarvis.agents.errors import AgentTickCancelled
from openjarvis.agents.monitor_operative import MonitorOperativeAgent
from openjarvis.core.registry import AgentRegistry
from openjarvis.core.types import ToolResult


def _make_engine(content: str = "Hello") -> MagicMock:
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.generate.return_value = {
        "content": content,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "test-model",
        "finish_reason": "stop",
    }
    return engine


class TestMonitorOperativeAgent:
    def test_registration(self) -> None:
        # Import triggers registration; re-register after autouse fixture
        # clears the registry (same pattern as test_monitor.py)
        import openjarvis.agents.monitor_operative  # noqa: F401

        if not AgentRegistry.contains("monitor_operative"):
            AgentRegistry.register_value("monitor_operative", MonitorOperativeAgent)
        assert AgentRegistry.contains("monitor_operative")
        cls = AgentRegistry.get("monitor_operative")
        assert cls is MonitorOperativeAgent

    def test_instantiation(self) -> None:
        engine = _make_engine()
        agent = MonitorOperativeAgent(engine, "test-model")
        assert agent.agent_id == "monitor_operative"
        assert agent.accepts_tools is True

    def test_default_strategies(self) -> None:
        engine = _make_engine()
        agent = MonitorOperativeAgent(engine, "test-model")
        assert agent._memory_extraction == "causality_graph"
        assert agent._observation_compression == "summarize"
        assert agent._retrieval_strategy == "hybrid_with_self_eval"
        assert agent._task_decomposition == "phased"

    def test_custom_strategies(self) -> None:
        engine = _make_engine()
        agent = MonitorOperativeAgent(
            engine,
            "test-model",
            memory_extraction="scratchpad",
            observation_compression="none",
            retrieval_strategy="keyword",
            task_decomposition="monolithic",
        )
        assert agent._memory_extraction == "scratchpad"
        assert agent._observation_compression == "none"

    def test_simple_run(self) -> None:
        engine = _make_engine("The answer is 42.")
        agent = MonitorOperativeAgent(engine, "test-model")
        result = agent.run("What is the answer?")
        assert result.content == "The answer is 42."
        assert result.turns >= 1

    def test_blank_result_does_not_replace_persisted_state(self) -> None:
        memory = MagicMock()
        agent = MonitorOperativeAgent(
            _make_engine(),
            "test-model",
            operator_id="watcher",
            memory_backend=memory,
        )

        agent._auto_persist_state(" \n\t")

        memory.store.assert_not_called()

    @pytest.mark.parametrize("native", [True, False])
    def test_cancellation_after_tool_stops_further_work(self, native) -> None:
        cancelled = False
        agent = MonitorOperativeAgent(
            _make_engine(),
            "test-model",
            cancellation_requested=lambda: cancelled,
        )
        response = {
            "content": 'Action: example\nAction Input: {}',
            "usage": {},
        }
        if native:
            response["tool_calls"] = [
                {"id": "one", "name": "example", "arguments": "{}"},
                {"id": "two", "name": "example", "arguments": "{}"},
            ]
        agent._generate = MagicMock(return_value=response)

        def execute(call):
            nonlocal cancelled
            cancelled = True
            return ToolResult(tool_name=call.name, content="done")

        agent._executor.execute = MagicMock(side_effect=execute)
        with pytest.raises(AgentTickCancelled):
            agent.run("Work")
        assert agent._executor.execute.call_count == 1
        assert agent._generate.call_count == 1

    def test_cancellation_after_model_response_blocks_tools(self) -> None:
        cancelled = False
        agent = MonitorOperativeAgent(
            _make_engine(),
            "test-model",
            cancellation_requested=lambda: cancelled,
        )

        def generate(*args, **kwargs):
            nonlocal cancelled
            cancelled = True
            return {
                "content": "",
                "tool_calls": [{"id": "one", "name": "example", "arguments": "{}"}],
            }

        agent._generate = MagicMock(side_effect=generate)
        agent._executor.execute = MagicMock()
        with pytest.raises(AgentTickCancelled):
            agent.run("Work")
        agent._executor.execute.assert_not_called()
