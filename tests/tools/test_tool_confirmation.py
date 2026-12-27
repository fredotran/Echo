"""Tests for [security] confirm_tools — operator-listed tools routed through
the confirmation gate even when ToolSpec.requires_confirmation is False."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.security.runtime import agent_security_kwargs, wire_agent_security
from openjarvis.tools._stubs import (
    BaseTool,
    ToolExecutor,
    ToolSpec,
    auto_approve_confirm,
)


class _WriteTool(BaseTool):
    """A tool that is NOT hard-gated (requires_confirmation=False)."""

    tool_id = "write_thing"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="write_thing",
            description="Writes a thing.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        )

    def execute(self, **params) -> ToolResult:
        self.calls += 1
        return ToolResult(
            tool_name="write_thing",
            content=f"wrote {params.get('path', '')}",
            success=True,
        )


def _call(name: str = "write_thing") -> ToolCall:
    return ToolCall(
        id="t1",
        name=name,
        arguments='{"path": "/tmp/x"}',
    )


class TestConfirmToolsGate:
    def test_listed_tool_prompts_and_runs_on_approve(self):
        tool = _WriteTool()
        prompts = []
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=lambda p: prompts.append(p) or True,
            confirm_tools=["write_thing"],
        )
        result = executor.execute(_call())
        assert result.success is True
        assert tool.calls == 1
        assert len(prompts) == 1
        assert "write_thing" in prompts[0]

    def test_listed_tool_denied_by_user(self):
        tool = _WriteTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=lambda _p: False,
            confirm_tools=["write_thing"],
        )
        result = executor.execute(_call())
        assert result.success is False
        assert "denied" in result.content
        assert tool.calls == 0

    def test_listed_tool_fails_closed_without_callback(self):
        tool = _WriteTool()
        executor = ToolExecutor([tool], confirm_tools=["write_thing"])
        result = executor.execute(_call())
        assert result.success is False
        assert "confirmation" in result.content
        assert tool.calls == 0

    def test_unlisted_tool_never_prompts(self):
        tool = _WriteTool()
        prompts = []
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=lambda p: prompts.append(p) or True,
            confirm_tools=["some_other_tool"],
        )
        result = executor.execute(_call())
        assert result.success is True
        assert prompts == []

    def test_empty_confirm_tools_preserves_default(self):
        tool = _WriteTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=lambda _p: True,
            confirm_tools=[],
        )
        result = executor.execute(_call())
        assert result.success is True

    def test_requires_confirmation_still_gated_without_listing(self):
        class _GatedTool(_WriteTool):
            @property
            def spec(self) -> ToolSpec:
                base = super().spec
                return ToolSpec(
                    name=base.name,
                    description=base.description,
                    parameters=base.parameters,
                    requires_confirmation=True,
                )

        tool = _GatedTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=lambda _p: False,
        )
        result = executor.execute(_call())
        assert result.success is False
        assert tool.calls == 0


class TestAutoApproveSentinel:
    """auto_approve_confirm is the silent fallback installed on non-interactive
    paths (managed-agent ticks, system.ask without a channel) when
    enforce_tool_confirmation=false. It satisfies natively-gated tools but
    must NOT satisfy [security] confirm_tools entries — those demand a real
    human callback a background tick cannot provide."""

    def test_sentinel_is_marked_and_approves(self):
        assert getattr(auto_approve_confirm, "_auto_approve", False) is True
        assert auto_approve_confirm("anything") is True

    def test_native_gated_tool_auto_approves(self):
        class _GatedTool(_WriteTool):
            @property
            def spec(self) -> ToolSpec:
                base = super().spec
                return ToolSpec(
                    name=base.name,
                    description=base.description,
                    parameters=base.parameters,
                    requires_confirmation=True,
                )

        tool = _GatedTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=auto_approve_confirm,
        )
        result = executor.execute(_call())
        assert result.success is True
        assert tool.calls == 1

    def test_listed_tool_fails_closed_with_sentinel(self):
        tool = _WriteTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=auto_approve_confirm,
            confirm_tools=["write_thing"],
        )
        result = executor.execute(_call())
        assert result.success is False
        assert "auto-approve" in result.content
        assert tool.calls == 0

    def test_unlisted_tool_unaffected_by_sentinel(self):
        tool = _WriteTool()
        executor = ToolExecutor(
            [tool],
            interactive=True,
            confirm_callback=auto_approve_confirm,
            confirm_tools=["some_other_tool"],
        )
        result = executor.execute(_call())
        assert result.success is True
        assert tool.calls == 1


class _DummyAgent:
    """Minimal agent stand-in exposing an executor like real agents do."""

    accepts_tools = True

    def __init__(self, **kwargs) -> None:
        self._executor = ToolExecutor([_WriteTool()], **{
            k: v for k, v in kwargs.items() if k in (
                "interactive", "confirm_callback", "confirm_tools",
            )
        })


class TestWireAgentSecurityConfirmTools:
    def test_wire_sets_executor_confirm_tools(self):
        agent = _DummyAgent()
        assert agent._executor._confirm_tools == frozenset()
        wire_agent_security(agent, confirm_tools=["write_thing", " file_read "])
        assert agent._executor._confirm_tools == frozenset(
            {"write_thing", "file_read"}
        )

    def test_wire_without_confirm_tools_keeps_existing(self):
        agent = _DummyAgent(confirm_tools=["preexisting"])
        wire_agent_security(agent, capability_policy=None)
        assert agent._executor._confirm_tools == frozenset({"preexisting"})

    def test_wire_empty_list_clears(self):
        agent = _DummyAgent(confirm_tools=["write_thing"])
        wire_agent_security(agent, confirm_tools=[])
        assert agent._executor._confirm_tools == frozenset()


class _CtorAgent:
    """Agent whose __init__ accepts confirm_tools explicitly."""

    accepts_tools = True

    def __init__(self, engine=None, model="", **kwargs) -> None:
        self._executor = ToolExecutor([_WriteTool()], **kwargs)


class _NoKwargAgent:
    accepts_tools = True

    def __init__(self, engine=None, model="") -> None:
        self._executor = ToolExecutor([_WriteTool()])


class TestAgentSecurityKwargs:
    def test_confirm_tools_passed_when_accepted(self):
        kwargs = agent_security_kwargs(
            _CtorAgent, confirm_tools=["write_thing"]
        )
        assert kwargs["confirm_tools"] == ["write_thing"]

    def test_confirm_tools_omitted_when_not_accepted(self):
        kwargs = agent_security_kwargs(
            _NoKwargAgent, confirm_tools=["write_thing"]
        )
        assert "confirm_tools" not in kwargs

    def test_confirm_tools_omitted_when_none(self):
        kwargs = agent_security_kwargs(_CtorAgent)
        assert "confirm_tools" not in kwargs


class TestBindSystemAutoApprove:
    """ManagedAgentTool.bind_system installs the marked sentinel whenever
    enforce_tool_confirmation=false — even with confirm_tools configured,
    because the gate (not bind_system) decides which tools the sentinel may
    satisfy."""

    @staticmethod
    def _system(enforce: bool, executor=None, confirm_tools=None):
        security = SimpleNamespace(
            enforce_tool_confirmation=enforce,
            confirm_tools=(
                ["managed_agent"] if confirm_tools is None else confirm_tools
            ),
        )
        return SimpleNamespace(
            config=SimpleNamespace(security=security),
            agent_executor=(
                executor
                if executor is not None
                else SimpleNamespace(_confirm_callback=None)
            ),
        )

    def test_installs_sentinel_with_confirm_tools_configured(self):
        from openjarvis.tools.managed_agent import ManagedAgentTool

        ex = SimpleNamespace(_confirm_callback=None)
        tool = ManagedAgentTool()
        tool.bind_system(self._system(enforce=False, executor=ex))
        assert ex._confirm_callback is auto_approve_confirm

    def test_installs_sentinel_without_confirm_tools(self):
        from openjarvis.tools.managed_agent import ManagedAgentTool

        ex = SimpleNamespace(_confirm_callback=None)
        tool = ManagedAgentTool()
        tool.bind_system(
            self._system(enforce=False, executor=ex, confirm_tools=[])
        )
        assert ex._confirm_callback is auto_approve_confirm

    def test_does_not_override_existing_callback(self):
        from openjarvis.tools.managed_agent import ManagedAgentTool

        existing = lambda _p: False  # noqa: E731
        ex = SimpleNamespace(_confirm_callback=existing)
        tool = ManagedAgentTool()
        tool.bind_system(self._system(enforce=False, executor=ex))
        assert ex._confirm_callback is existing

    def test_no_install_when_enforcement_enabled(self):
        from openjarvis.tools.managed_agent import ManagedAgentTool

        ex = SimpleNamespace(_confirm_callback=None)
        tool = ManagedAgentTool()
        tool.bind_system(self._system(enforce=True, executor=ex))
        assert ex._confirm_callback is None


class TestConfigParsing:
    def test_confirm_tools_parses_from_toml(self, tmp_path):
        import tomllib
        from openjarvis.core.config import load_config

        toml_file = tmp_path / "config.toml"
        toml_file.write_text(
            '[security]\nconfirm_tools = ["file_write", "web_search"]\n'
        )
        cfg = load_config(toml_file)
        assert cfg.security.confirm_tools == ["file_write", "web_search"]

    def test_confirm_tools_defaults_empty(self):
        from openjarvis.core.config import SecurityConfig

        assert SecurityConfig().confirm_tools == []
