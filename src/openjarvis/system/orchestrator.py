"""Executes user queries through the engine or through an agent."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from openjarvis.core.types import Message, Role
from openjarvis.tools._stubs import BaseTool

if TYPE_CHECKING:
    from openjarvis.system.protocols import OrchestratorDeps

logger = logging.getLogger(__name__)

# Complexity score at or above which a turn may escalate to the configured
# ``model_long`` preset. Matches HeuristicRouter's "prefer larger model" rule.
_ESCALATION_COMPLEXITY_THRESHOLD = 0.55


class QueryOrchestrator:
    def __init__(self, system: OrchestratorDeps) -> None:
        self._system = system

    def _resolve_turn(self, query: str) -> tuple[str, bool]:
        """Pick the model for this turn and flag code-looking queries.

        Returns ``(model, is_code_turn)``. ``is_code_turn`` mirrors the
        complexity scorer's ``has_code`` signal regardless of which model
        was selected — callers use it to give code turns a larger
        ``max_tokens`` budget (file-writing tool payloads need the room).
        """
        s = self._system
        intel = s.config.intelligence
        base = s.model or intel.default_model
        try:
            from openjarvis.learning.routing.complexity import score_complexity

            result = score_complexity(query)
            signals = result.signals
            is_code = bool(signals.get("has_code"))
            if is_code:
                upgrade = intel.model_code or intel.model_long
            elif result.score >= _ESCALATION_COMPLEXITY_THRESHOLD or signals.get(
                "has_reasoning"
            ):
                upgrade = intel.model_long or intel.model_code
            else:
                upgrade = ""
        except Exception as exc:
            logger.debug("Complexity scoring failed, keeping %r: %s", base, exc)
            return base, False
        if not upgrade or upgrade == base:
            return base, is_code
        try:
            available = s.engine.list_models() or []
        except Exception:
            available = []
        if available and upgrade not in available:
            # Expected on single-engine setups (e.g. the voice channel, which
            # only sees the :8080 model list): the preset simply cannot be
            # served here, so keeping the base model is routine — not worth
            # an INFO line on every complex turn.
            logger.debug(
                "Upgrade model %r not available on engine; keeping %r",
                upgrade,
                base,
            )
            return base, is_code
        logger.info("Complex turn: upgrading model %r → %r", base, upgrade)
        return upgrade, is_code

    def _resolve_turn_model(self, query: str) -> str:
        """Pick the model for this turn.

        Defaults to the system model. When the ``model_code`` / ``model_long``
        presets are configured and the query looks like a code task or scores
        above the complexity threshold, the matching preset is used instead —
        provided the engine can actually serve it. Presets left empty keep the
        historical single-model behavior.
        """
        return self._resolve_turn(query)[0]

    def ask(
        self,
        query: str,
        *,
        context: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        agent: Optional[str] = None,
        tools: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        operator_id: Optional[str] = None,
        prior_messages: Optional[List[Message]] = None,
        on_sentence: Optional[Any] = None,
        confirm_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Execute a query through the system and return a result dict.

        *on_sentence*, when provided, is called with each completed sentence
        of the reply as it is generated (progressive speech for voice
        channels). Returning ``False`` from the callback stops generation
        early. The result dict gains ``_streamed_audio=True`` when at least
        one sentence was delivered, telling the channel not to re-speak the
        full reply.
        """
        s = self._system
        if temperature is None:
            temperature = s.config.intelligence.temperature

        turn_model, code_turn = self._resolve_turn(query)

        if max_tokens is None:
            max_tokens = s.config.intelligence.max_tokens
            if code_turn and s.config.intelligence.code_max_tokens > 0:
                max_tokens = s.config.intelligence.code_max_tokens
        messages = [Message(role=Role.USER, content=query)]

        if context and s.config.agent.context_from_memory:
            try:
                from openjarvis.memory import load_configured_facts
                from openjarvis.tools.storage.context import (
                    ContextConfig,
                    inject_context,
                )

                ctx_cfg = ContextConfig(
                    top_k=s.config.memory.context_top_k,
                    min_score=s.config.memory.context_min_score,
                    max_context_tokens=s.config.memory.context_max_tokens,
                )
                facts = load_configured_facts(s.config)
                messages = inject_context(
                    query,
                    messages,
                    s.memory_backend,
                    config=ctx_cfg,
                    facts=facts,
                )
            except Exception as exc:
                logger.warning("Failed to inject memory context: %s", exc)

        use_agent = agent or s.agent_name
        if not agent and use_agent != "none":
            detected = self._detect_agent_intent(query)
            if detected:
                use_agent = detected
        if use_agent and use_agent != "none":
            return self._run_agent(
                query,
                messages,
                use_agent,
                tools,
                temperature,
                max_tokens,
                system_prompt=system_prompt,
                operator_id=operator_id,
                prior_messages=prior_messages,
                model=turn_model,
                on_sentence=on_sentence,
                confirm_callback=confirm_callback,
            )

        if on_sentence is not None:
            from openjarvis.engine._stream_sync import generate_stream_sync

            emitted = {"sentences": 0}

            def _tracked(sentence: str) -> bool:
                emitted["sentences"] += 1
                return on_sentence(sentence)

            result = generate_stream_sync(
                s.engine,
                messages,
                model=turn_model,
                temperature=temperature,
                max_tokens=max_tokens,
                on_sentence=_tracked,
            )
            return {
                "content": result.get("content", ""),
                "usage": result.get("usage", {}),
                "model": turn_model,
                "engine": s.engine_key,
                "_streamed_audio": emitted["sentences"] > 0,
            }

        result = s.engine.generate(
            messages,
            model=turn_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {
            "content": result.get("content", ""),
            "usage": result.get("usage", {}),
            "model": turn_model,
            "engine": s.engine_key,
        }

    def _detect_agent_intent(self, query: str) -> Optional[str]:
        """Detect if a query should be routed to a specific agent."""
        import re

        from openjarvis.core.registry import AgentRegistry

        if re.search(
            r"\b(good\s+morning|morning\s+digest|daily\s+briefing|morning\s+briefing)\b",
            query,
            re.IGNORECASE,
        ):
            if AgentRegistry.contains("morning_digest"):
                return "morning_digest"

        return None

    def _run_agent(
        self,
        query,
        messages,
        agent_name,
        tool_names,
        temperature,
        max_tokens,
        *,
        system_prompt=None,
        operator_id=None,
        prior_messages=None,
        model=None,
        on_sentence=None,
        confirm_callback=None,
    ) -> Dict[str, Any]:
        """Run through an agent."""
        from openjarvis.agents._stubs import AgentContext
        from openjarvis.core.events import EventType
        from openjarvis.core.registry import AgentRegistry

        s = self._system
        turn_model = model or s.model

        try:
            agent_cls = AgentRegistry.get(agent_name)
        except KeyError:
            return {"content": f"Unknown agent: {agent_name}", "error": True}

        agent_tools = s.tools
        if tool_names:
            agent_tools = self._build_tools(tool_names, model=turn_model)

        ctx = AgentContext()

        if prior_messages:
            for msg in prior_messages:
                ctx.conversation.add(msg)

        if messages and len(messages) > 1:
            for msg in messages[:-1]:
                ctx.conversation.add(msg)

        agent_kwargs: Dict[str, Any] = {
            "bus": s.bus,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if getattr(agent_cls, "accepts_tools", False):
            agent_kwargs["tools"] = agent_tools
            agent_kwargs["max_turns"] = s.config.agent.max_turns
            agent_kwargs["agent_id"] = agent_name
            if s.capability_policy is not None:
                agent_kwargs["capability_policy"] = s.capability_policy
            if getattr(s, "rate_limiter", None) is not None:
                agent_kwargs["rate_limiter"] = s.rate_limiter
            examples = getattr(s, "_skill_few_shot_examples", None)
            if examples:
                agent_kwargs["skill_few_shot_examples"] = examples
        from openjarvis.security.runtime import agent_security_kwargs

        agent_kwargs.update(
            agent_security_kwargs(
                agent_cls,
                capability_policy=s.capability_policy,
                rate_limiter=getattr(s, "rate_limiter", None),
                agent_id=agent_name,
                confirm_tools=getattr(
                    s.config.security, "confirm_tools", None
                ),
            )
        )
        if system_prompt is None:
            _cfg_prompt = getattr(s.config.agent, "system_prompt", "") or ""
            if _cfg_prompt.strip():
                system_prompt = _cfg_prompt
        if system_prompt is not None:
            agent_kwargs["system_prompt"] = system_prompt
        if operator_id is not None:
            agent_kwargs["operator_id"] = operator_id
            agent_kwargs["session_store"] = s.session_store
            agent_kwargs["memory_backend"] = s.memory_backend

        if agent_name == "morning_digest" and hasattr(s.config, "digest"):
            dc = s.config.digest
            section_sources = {}
            for sec in dc.sections:
                sc = getattr(dc, sec, None)
                if sc and hasattr(sc, "sources"):
                    section_sources[sec] = sc.sources
            agent_kwargs.update(
                {
                    "persona": dc.persona,
                    "sections": dc.sections,
                    "section_sources": section_sources,
                    "timezone": dc.timezone,
                    "voice_id": dc.voice_id,
                    "voice_speed": dc.voice_speed,
                    "tts_backend": dc.tts_backend,
                    "honorific": dc.honorific,
                }
            )
            from openjarvis.tools.digest_collect import DigestCollectTool
            from openjarvis.tools.text_to_speech import TextToSpeechTool

            digest_tools = [DigestCollectTool(), TextToSpeechTool()]
            existing = agent_kwargs.get("tools", [])
            agent_kwargs["tools"] = digest_tools + list(existing)

        # Wire the SystemPromptBuilder so SOUL.md / MEMORY.md / USER.md reach the
        # model on channel turns too, like cli/serve.py and sdk.py. Skipped when
        # the caller passed its own system_prompt, which the builder would
        # replace; agents whose __init__ lacks the kwarg opt out.
        import inspect

        if (
            system_prompt is None
            and "prompt_builder" in inspect.signature(agent_cls.__init__).parameters
        ):
            from openjarvis.prompt.builder import SystemPromptBuilder

            agent_kwargs["prompt_builder"] = SystemPromptBuilder(
                agent_template=s.config.agent.default_system_prompt or "",
                memory_files_config=s.config.memory_files,
                system_prompt_config=s.config.system_prompt,
            )

        # Channel/voice turns have no TTY to answer ToolSpec.requires_confirmation
        # prompts, so tools like shell_exec and git_commit hard-fail without a
        # callback. A real callback supplied by the channel (voice yes/no)
        # always wins — the operator hears the question aloud even when
        # enforce_tool_confirmation is false. Without one, disabling
        # enforcement auto-approves (the same policy the managed-agent HTTP
        # routes use); the default (true) keeps fail-closed. The fallback is
        # the marked auto_approve_confirm sentinel so [security] confirm_tools
        # entries still fail closed without a real human callback.
        params = inspect.signature(agent_cls.__init__).parameters
        if confirm_callback is not None and "confirm_callback" in params:
            agent_kwargs["interactive"] = True
            agent_kwargs["confirm_callback"] = confirm_callback
        elif not getattr(s.config.security, "enforce_tool_confirmation", True):
            if "confirm_callback" in params:
                from openjarvis.tools._stubs import auto_approve_confirm

                agent_kwargs["interactive"] = True
                agent_kwargs["confirm_callback"] = auto_approve_confirm

        try:
            ag = agent_cls(s.engine, turn_model, **agent_kwargs)
        except TypeError:
            try:
                ag = agent_cls(s.engine, turn_model)
            except TypeError:
                ag = agent_cls()

        from openjarvis.security.runtime import wire_agent_security

        wire_agent_security(
            ag,
            bus=s.bus,
            capability_policy=s.capability_policy,
            rate_limiter=getattr(s, "rate_limiter", None),
            agent_id=agent_name,
            confirm_tools=getattr(s.config.security, "confirm_tools", None),
        )

        telemetry_events: List[Dict[str, Any]] = []

        def _on_inference_end(event: Any) -> None:
            telemetry_events.append(event.data if hasattr(event, "data") else event)

        s.bus.subscribe(EventType.INFERENCE_END, _on_inference_end)

        streamed_sentences = {"count": 0}
        run_kwargs: Dict[str, Any] = {}
        if on_sentence is not None:

            def _tracked_sentence(sentence: str) -> bool:
                streamed_sentences["count"] += 1
                return on_sentence(sentence)

            # Only agents whose run() accepts **kwargs (or an explicit
            # on_sentence) can stream; others silently keep the blocking path.
            try:
                run_params = inspect.signature(ag.run).parameters
                accepts_sentence_cb = "on_sentence" in run_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in run_params.values()
                )
            except (TypeError, ValueError):
                accepts_sentence_cb = False
            if accepts_sentence_cb:
                run_kwargs["on_sentence"] = _tracked_sentence

        # Check trace_store (set at build time) instead of config.traces.enabled
        # because the shared config singleton can be mutated by other SystemBuilder
        # instances (e.g. the judge backend).
        try:
            if s.trace_store is not None:
                from openjarvis.traces.collector import TraceCollector

                collector = TraceCollector(
                    ag,
                    store=s.trace_store,
                    bus=s.bus,
                )
                result = collector.run(query, context=ctx, **run_kwargs)
                s.trace_collector = collector
            else:
                result = ag.run(query, context=ctx, **run_kwargs)
        finally:
            s.bus.unsubscribe(EventType.INFERENCE_END, _on_inference_end)

        _telemetry: Dict[str, Any] = {}
        if telemetry_events:
            total_energy = sum(e.get("energy_joules", 0.0) for e in telemetry_events)
            total_latency = sum(e.get("latency", 0.0) for e in telemetry_events)
            power_vals = [
                e.get("power_watts", 0.0)
                for e in telemetry_events
                if e.get("power_watts", 0.0) > 0
            ]
            util_vals = [
                e.get("gpu_utilization_pct", 0.0)
                for e in telemetry_events
                if e.get("gpu_utilization_pct", 0.0) > 0
            ]
            throughput_vals = [
                e.get("throughput_tok_per_sec", 0.0)
                for e in telemetry_events
                if e.get("throughput_tok_per_sec", 0.0) > 0
            ]
            _telemetry = {
                "ttft": telemetry_events[0].get("ttft", 0.0),
                "energy_joules": total_energy,
                "power_watts": (
                    sum(power_vals) / len(power_vals) if power_vals else 0.0
                ),
                "gpu_utilization_pct": (
                    sum(util_vals) / len(util_vals) if util_vals else 0.0
                ),
                "throughput_tok_per_sec": (
                    sum(throughput_vals) / len(throughput_vals)
                    if throughput_vals
                    else 0.0
                ),
                "gpu_memory_used_gb": max(
                    (e.get("gpu_memory_used_gb", 0.0) for e in telemetry_events),
                    default=0.0,
                ),
                "gpu_temperature_c": max(
                    (e.get("gpu_temperature_c", 0.0) for e in telemetry_events),
                    default=0.0,
                ),
                "inference_calls": len(telemetry_events),
                "total_inference_latency": total_latency,
            }

        return {
            "content": result.content,
            "usage": getattr(result, "usage", {}),
            "tool_results": [
                {
                    "tool_name": tr.tool_name,
                    "content": tr.content,
                    "success": tr.success,
                    "arguments": tr.metadata.get("arguments", {}),
                }
                for tr in getattr(result, "tool_results", [])
            ],
            "turns": getattr(result, "turns", 1),
            "metadata": getattr(result, "metadata", {}),
            "model": turn_model,
            "engine": s.engine_key,
            "_telemetry": _telemetry,
            "_streamed_audio": streamed_sentences["count"] > 0,
        }

    def _build_tools(
        self, tool_names: List[str], model: Optional[str] = None
    ) -> List[BaseTool]:
        """Build tool instances from tool names."""
        from openjarvis.core.registry import ToolRegistry

        s = self._system
        tools: List[BaseTool] = []
        for name in tool_names:
            try:
                bound = next(
                    (
                        tool for tool in s.tools
                        if name in ("managed_agent", "devin_launch")
                        and getattr(tool, "tool_id", None) == name
                    ),
                    None,
                )
                if bound is not None:
                    tools.append(bound)
                elif name == "retrieval" and s.memory_backend:
                    from openjarvis.tools.retrieval import RetrievalTool

                    tools.append(RetrievalTool(s.memory_backend))
                elif name == "llm":
                    from openjarvis.tools.llm_tool import LLMTool

                    tools.append(LLMTool(s.engine, model=model or s.model))
                elif name in {
                    "file_read",
                    "file_write",
                    "apply_patch",
                    "browser_screenshot",
                } and ToolRegistry.contains(name):
                    from openjarvis.tools._paths import file_tool_kwargs

                    tools.append(
                        ToolRegistry.create(name, **file_tool_kwargs(name, s.config))
                    )
                elif ToolRegistry.contains(name):
                    tools.append(ToolRegistry.create(name))
            except Exception as exc:
                logger.warning("Failed to build tool %r: %s", name, exc)
        return tools
