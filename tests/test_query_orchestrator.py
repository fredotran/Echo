"""Isolated QueryOrchestrator tests using a minimal fake system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from openjarvis.agents._stubs import AgentResult
from openjarvis.core.config import JarvisConfig
from openjarvis.core.events import EventBus
from openjarvis.core.types import Message, Role
from openjarvis.system import QueryOrchestrator


class _FakeEngine:
    def __init__(self, reply: Dict[str, Any]) -> None:
        self._reply = reply
        self.calls: List[Dict[str, Any]] = []

    def generate(self, messages, *, model, temperature, max_tokens, **_):
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self._reply

    def list_models(self):
        return []


@dataclass
class _FakeSystem:
    """Minimum surface QueryOrchestrator reads — no subsystems wired."""

    config: JarvisConfig = field(default_factory=JarvisConfig)
    bus: EventBus = field(default_factory=EventBus)
    engine: Any = None
    engine_key: str = "fake"
    model: str = "fake-model"
    agent_name: str = ""
    tools: List[Any] = field(default_factory=list)
    memory_backend: Optional[Any] = None
    capability_policy: Optional[Any] = None
    session_store: Optional[Any] = None
    trace_store: Optional[Any] = None
    trace_collector: Optional[Any] = None
    _skill_few_shot_examples: Optional[List[str]] = None


class TestAskDirectEngineMode:
    def test_direct_engine_returns_content(self):
        engine = _FakeEngine({"content": "hi there", "usage": {"tokens": 4}})
        system = _FakeSystem(engine=engine)
        orchestrator = QueryOrchestrator(system)

        result = orchestrator.ask("hello", context=False)

        assert result["content"] == "hi there"
        assert result["usage"] == {"tokens": 4}
        assert result["model"] == "fake-model"
        assert result["engine"] == "fake"

    def test_forwards_temperature_and_max_tokens(self):
        engine = _FakeEngine({"content": ""})
        system = _FakeSystem(engine=engine)
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask("q", context=False, temperature=0.9, max_tokens=128)

        assert engine.calls[0]["temperature"] == 0.9
        assert engine.calls[0]["max_tokens"] == 128

    def test_uses_config_defaults_when_omitted(self):
        engine = _FakeEngine({"content": ""})
        config = JarvisConfig()
        config.intelligence.temperature = 0.42
        config.intelligence.max_tokens = 77
        system = _FakeSystem(config=config, engine=engine)
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask("q", context=False)

        assert engine.calls[0]["temperature"] == 0.42
        assert engine.calls[0]["max_tokens"] == 77


class TestCodeTurnTokenBudget:
    """Code-flagged turns get ``code_max_tokens`` instead of ``max_tokens``."""

    @staticmethod
    def _code_config(**overrides):
        config = JarvisConfig()
        config.intelligence.max_tokens = 512
        config.intelligence.code_max_tokens = 4096
        for key, value in overrides.items():
            setattr(config.intelligence, key, value)
        return config

    def test_code_turn_uses_code_max_tokens(self):
        engine = _FakeEngine({"content": "def f(): ..."})
        system = _FakeSystem(
            config=self._code_config(), engine=engine, agent_name="none"
        )
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask("Write a Python function that sorts a list", context=False)

        assert engine.calls[0]["max_tokens"] == 4096

    def test_non_code_turn_keeps_max_tokens(self):
        engine = _FakeEngine({"content": "sunny"})
        system = _FakeSystem(
            config=self._code_config(), engine=engine, agent_name="none"
        )
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask("what is the weather", context=False)

        assert engine.calls[0]["max_tokens"] == 512

    def test_code_max_tokens_zero_keeps_default(self):
        engine = _FakeEngine({"content": "def f(): ..."})
        system = _FakeSystem(
            config=self._code_config(code_max_tokens=0),
            engine=engine,
            agent_name="none",
        )
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask("Write a Python function that sorts a list", context=False)

        assert engine.calls[0]["max_tokens"] == 512

    def test_explicit_max_tokens_not_overridden(self):
        engine = _FakeEngine({"content": "def f(): ..."})
        system = _FakeSystem(
            config=self._code_config(), engine=engine, agent_name="none"
        )
        orchestrator = QueryOrchestrator(system)

        orchestrator.ask(
            "Write a Python function that sorts a list",
            context=False,
            max_tokens=128,
        )

        assert engine.calls[0]["max_tokens"] == 128


class TestAskAgentRouting:
    def test_agent_none_stays_on_engine(self):
        engine = _FakeEngine({"content": "engine path"})
        system = _FakeSystem(engine=engine, agent_name="none")
        orchestrator = QueryOrchestrator(system)

        result = orchestrator.ask("plain question", context=False)

        assert result["content"] == "engine path"
        assert len(engine.calls) == 1

    def test_unknown_agent_returns_error_dict(self):
        engine = _FakeEngine({"content": ""})
        system = _FakeSystem(engine=engine, agent_name="does_not_exist")
        orchestrator = QueryOrchestrator(system)

        result = orchestrator.ask("q", context=False)

        assert result.get("error") is True
        assert "does_not_exist" in result["content"]


class TestDetectAgentIntent:
    @pytest.mark.parametrize(
        "query",
        [
            "good morning",
            "morning digest please",
            "can you run the daily briefing",
            "morning briefing time",
        ],
    )
    def test_morning_digest_triggers(self, query):
        from openjarvis.core.registry import AgentRegistry

        # Register a stub so the intent check returns the name.
        try:
            AgentRegistry.get("morning_digest")
            registered = True
        except KeyError:
            registered = False

        system = _FakeSystem()
        orchestrator = QueryOrchestrator(system)
        detected = orchestrator._detect_agent_intent(query)

        if registered:
            assert detected == "morning_digest"
        else:
            assert detected is None

    def test_plain_query_returns_none(self):
        system = _FakeSystem()
        orchestrator = QueryOrchestrator(system)
        assert orchestrator._detect_agent_intent("what's the weather") is None


class TestRunAgentPersonaWiring:
    @staticmethod
    def _run(
        system_prompt: Optional[str], configured_prompt: str = ""
    ) -> Dict[str, Any]:
        seen: Dict[str, Any] = {}

        class _Agent:
            mode = "function_calling"

            def __init__(
                self, engine, model, *, prompt_builder=None, system_prompt=None, **_
            ):
                seen["prompt_builder"] = prompt_builder
                seen["system_prompt"] = system_prompt

            def run(self, *_, **__):
                return AgentResult(content="hi", turns=1)

        system = _FakeSystem()
        system.config.agent.system_prompt = configured_prompt
        orch = QueryOrchestrator(system)
        with patch("openjarvis.core.registry.AgentRegistry.get", return_value=_Agent):
            orch._run_agent(
                "hi",
                [Message(role=Role.USER, content="hi")],
                "orchestrator",
                None,
                0.7,
                1024,
                system_prompt=system_prompt,
            )
        return seen

    def test_channel_turn_gets_the_persona_prompt_builder(self):
        assert self._run(None)["prompt_builder"] is not None

    def test_explicit_system_prompt_is_not_replaced(self):
        seen = self._run("custom prompt", "configured prompt")
        assert seen["prompt_builder"] is None
        assert seen["system_prompt"] == "custom prompt"

    def test_configured_system_prompt_reaches_agent(self):
        seen = self._run(None, "Configured channel persona")
        assert seen["system_prompt"] == "Configured channel persona"
        assert seen["prompt_builder"] is None

    @pytest.mark.parametrize("configured_prompt", ["", " \t\n"])
    def test_blank_config_preserves_persona_builder(self, configured_prompt):
        seen = self._run(None, configured_prompt)
        assert seen["system_prompt"] is None
        assert seen["prompt_builder"] is not None

    def test_explicit_empty_prompt_overrides_config(self):
        seen = self._run("", "configured prompt")
        assert seen["system_prompt"] == ""
        assert seen["prompt_builder"] is None


class _StreamFakeEngine(_FakeEngine):
    """Engine whose ``stream_full`` yields the reply content in two chunks."""

    async def stream_full(self, messages, *, model, temperature, max_tokens, **kw):
        from openjarvis.engine._stubs import StreamChunk

        content = self._reply.get("content", "")
        mid = max(1, len(content) // 2)
        yield StreamChunk(content=content[:mid])
        yield StreamChunk(content=content[mid:])
        yield StreamChunk(finish_reason="stop")


class TestAskStreaming:
    def test_direct_engine_streams_sentences(self):
        engine = _StreamFakeEngine({"content": "Hello world. Bye now."})
        system = _FakeSystem(engine=engine, agent_name="none")
        orchestrator = QueryOrchestrator(system)
        spoken: List[str] = []

        result = orchestrator.ask("hi", context=False, on_sentence=spoken.append)

        assert result["content"] == "Hello world. Bye now."
        assert result["_streamed_audio"] is True
        assert spoken == ["Hello world.", "Bye now."]
        # Streaming path used — blocking generate never called.
        assert engine.calls == []

    def test_direct_engine_without_callback_stays_blocking(self):
        engine = _FakeEngine({"content": "plain"})
        system = _FakeSystem(engine=engine, agent_name="none")
        orchestrator = QueryOrchestrator(system)

        result = orchestrator.ask("hi", context=False)

        assert result["content"] == "plain"
        assert "_streamed_audio" not in result
        assert len(engine.calls) == 1

    def test_run_agent_forwards_on_sentence_to_run(self):
        seen: Dict[str, Any] = {}

        class _Agent:
            def __init__(self, engine, model, **_):
                pass

            def run(self, *args, **kwargs):
                seen.update(kwargs)
                return AgentResult(content="hi", turns=1)

        system = _FakeSystem()
        system.config.agent.system_prompt = ""
        orch = QueryOrchestrator(system)
        with patch("openjarvis.core.registry.AgentRegistry.get", return_value=_Agent):
            result = orch._run_agent(
                "hi",
                [Message(role=Role.USER, content="hi")],
                "orchestrator",
                None,
                0.7,
                1024,
                on_sentence=lambda s: True,
            )

        assert callable(seen.get("on_sentence"))
        # The agent never emitted a sentence, so the channel must still
        # speak the full reply.
        assert result["_streamed_audio"] is False

    def test_run_agent_without_callback_has_no_stream_flag_sentences(self):
        class _Agent:
            def __init__(self, engine, model, **_):
                pass

            def run(self, *args, **kwargs):
                return AgentResult(content="hi", turns=1)

        system = _FakeSystem()
        orch = QueryOrchestrator(system)
        with patch("openjarvis.core.registry.AgentRegistry.get", return_value=_Agent):
            result = orch._run_agent(
                "hi",
                [Message(role=Role.USER, content="hi")],
                "orchestrator",
                None,
                0.7,
                1024,
            )

        assert result["_streamed_audio"] is False
