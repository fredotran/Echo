"""Tests for the sync streaming bridge (engine/_stream_sync.py)."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from openjarvis.core.types import Message, Role
from openjarvis.engine._stubs import InferenceEngine, StreamChunk
from openjarvis.engine._stream_sync import (
    SentenceEmitter,
    generate_stream_sync,
    merge_tool_call_fragments,
    stream_full_sync,
)


class _ChunkEngine(InferenceEngine):
    """Engine yielding scripted StreamChunks from stream_full."""

    engine_id = "chunk-fake"

    def __init__(
        self,
        chunks: List[StreamChunk],
        *,
        fail_at: Optional[int] = None,
    ) -> None:
        self._chunks = list(chunks)
        self._fail_at = fail_at
        self.generate_calls = 0
        self.aclosed = False

    def generate(
        self,
        messages,
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kw: Any,
    ) -> Dict[str, Any]:
        self.generate_calls += 1
        return {
            "content": "generated fallback",
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            "finish_reason": "stop",
        }

    async def stream(
        self,
        messages,
        *,
        model: str,
        **kw: Any,
    ) -> AsyncIterator[str]:
        yield ""

    async def stream_full(
        self,
        messages,
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kw: Any,
    ) -> AsyncIterator[StreamChunk]:
        try:
            for i, chunk in enumerate(self._chunks):
                if self._fail_at is not None and i == self._fail_at:
                    raise RuntimeError("stream exploded")
                yield chunk
        finally:
            self.aclosed = True

    def list_models(self) -> List[str]:
        return ["m"]

    def health(self) -> bool:
        return True


def _msgs() -> List[Message]:
    return [Message(role=Role.USER, content="hi")]


class TestStreamFullSync:
    def test_yields_all_chunks(self):
        engine = _ChunkEngine(
            [
                StreamChunk(content="a"),
                StreamChunk(content="b"),
                StreamChunk(
                    finish_reason="stop",
                    usage={"total_tokens": 2},
                ),
            ]
        )
        chunks = list(stream_full_sync(engine, _msgs(), model="m"))
        assert [c.content for c in chunks[:2]] == ["a", "b"]
        assert chunks[-1].finish_reason == "stop"
        assert chunks[-1].usage == {"total_tokens": 2}

    def test_early_break_cancels_stream(self):
        engine = _ChunkEngine(
            [StreamChunk(content="a"), StreamChunk(content="b")]
        )
        it = stream_full_sync(engine, _msgs(), model="m")
        assert next(it).content == "a"
        it.close()
        deadline = time.time() + 2
        while not engine.aclosed and time.time() < deadline:
            time.sleep(0.02)
        assert engine.aclosed

    def test_stream_error_propagates(self):
        engine = _ChunkEngine(
            [StreamChunk(content="a")], fail_at=0
        )
        with pytest.raises(RuntimeError, match="stream exploded"):
            list(stream_full_sync(engine, _msgs(), model="m"))


class TestSentenceEmitter:
    def _emitter(self):
        spoken: List[str] = []
        emitter = SentenceEmitter(lambda s: spoken.append(s) or True)
        return emitter, spoken

    def test_sentence_boundaries(self):
        emitter, spoken = self._emitter()
        emitter.feed("Hello world. How are")
        assert spoken == ["Hello world."]
        emitter.flush()
        assert spoken == ["Hello world.", "How are"]

    def test_multiple_sentences_one_chunk(self):
        emitter, spoken = self._emitter()
        emitter.feed("One. Two. Three.")
        emitter.flush()
        assert spoken == ["One.", "Two.", "Three."]

    def test_think_block_never_spoken(self):
        emitter, spoken = self._emitter()
        emitter.feed("<think>secret reasoning</think>")
        emitter.feed("Visible answer.")
        emitter.flush()
        assert spoken == ["Visible answer."]
        assert all("secret" not in s for s in spoken)

    def test_split_think_tag_across_chunks(self):
        emitter, spoken = self._emitter()
        emitter.feed("<thi")
        emitter.feed("nk>reasoning</think>")
        emitter.feed(" Real answer here.")
        emitter.flush()
        assert spoken == ["Real answer here."]

    def test_unclosed_think_drops_rest(self):
        emitter, spoken = self._emitter()
        emitter.feed("Start. <think>never ends")
        emitter.flush()
        assert spoken == ["Start."]

    def test_callback_false_stops_emission(self):
        calls = []

        def cb(sentence: str) -> bool:
            calls.append(sentence)
            return False

        emitter = SentenceEmitter(cb)
        assert emitter.feed("First. Second. Third.") is False
        assert emitter.stopped
        assert calls == ["First."]
        emitter.flush()
        assert calls == ["First."]

    def test_overlong_sentence_force_flushes(self):
        emitter, spoken = self._emitter()
        emitter.feed("word " * 60)  # ~300 chars, no punctuation
        assert spoken, "expected a force-flushed chunk before flush()"
        assert all(len(s) <= 220 for s in spoken)
        emitter.flush()

    def test_ordered_list_marker_is_not_a_sentence(self):
        """The period of a ``1.`` ordinal must not emit the bare number —
        the synthesizer would read "one point" as a standalone utterance."""
        emitter, spoken = self._emitter()
        emitter.feed("1. premier point.")
        emitter.flush()
        assert spoken == ["1. premier point."]
        assert "1." not in spoken

    def test_ordered_list_items_split_at_real_sentence_ends(self):
        emitter, spoken = self._emitter()
        emitter.feed("1. premier point.\n2. second point.\n")
        emitter.flush()
        assert spoken == ["1. premier point.", "2. second point."]
        assert all(not s.strip().rstrip(".").isdigit() for s in spoken)

    def test_numbered_list_after_intro_sentence(self):
        emitter, spoken = self._emitter()
        emitter.feed("Voici la liste :\n1. alpha.\n2. beta.")
        emitter.flush()
        assert spoken[0] == "Voici la liste :\n1. alpha."
        assert spoken[1] == "2. beta."

    def test_real_sentence_end_after_number_still_splits(self):
        """A sentence ending in a small number mid-line keeps splitting —
        ordinals only skip at line starts."""
        emitter, spoken = self._emitter()
        emitter.feed("Il en reste 12. On continue.")
        emitter.flush()
        assert spoken == ["Il en reste 12.", "On continue."]


class TestMergeToolCallFragments:
    def test_merges_split_arguments(self):
        fragments = [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"a":'},
            },
            {
                "index": 0,
                "function": {"arguments": " 1}"},
            },
        ]
        merged = merge_tool_call_fragments(fragments)
        assert merged == [
            {
                "id": "call_1",
                "name": "calculator",
                "arguments": '{"a": 1}',
            }
        ]

    def test_multiple_calls_by_index(self):
        fragments = [
            {"index": 1, "function": {"name": "b", "arguments": "{}"}},
            {"index": 0, "function": {"name": "a", "arguments": "{}"}},
        ]
        merged = merge_tool_call_fragments(fragments)
        assert [m["name"] for m in merged] == ["a", "b"]

    def test_empty_arguments_default(self):
        merged = merge_tool_call_fragments(
            [{"index": 0, "function": {"name": "noop"}}]
        )
        assert merged[0]["arguments"] == "{}"


class TestGenerateStreamSync:
    def test_content_usage_finish_reason(self):
        engine = _ChunkEngine(
            [
                StreamChunk(content="Hello world. "),
                StreamChunk(content="Bye now."),
                StreamChunk(
                    finish_reason="stop",
                    usage={"prompt_tokens": 3, "completion_tokens": 4},
                ),
            ]
        )
        spoken: List[str] = []
        result = generate_stream_sync(
            engine, _msgs(), model="m", on_sentence=spoken.append
        )
        assert result["content"] == "Hello world. Bye now."
        assert result["finish_reason"] == "stop"
        assert result["usage"]["completion_tokens"] == 4
        assert spoken == ["Hello world.", "Bye now."]
        assert engine.generate_calls == 0

    def test_tool_calls_merged(self):
        engine = _ChunkEngine(
            [
                StreamChunk(
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"e": "1+1"}',
                            },
                        }
                    ]
                ),
                StreamChunk(finish_reason="tool_calls"),
            ]
        )
        result = generate_stream_sync(engine, _msgs(), model="m")
        assert result["tool_calls"] == [
            {
                "id": "c1",
                "name": "calculator",
                "arguments": '{"e": "1+1"}',
            }
        ]
        assert result["finish_reason"] == "tool_calls"

    def test_fallback_to_generate_before_any_output(self):
        engine = _ChunkEngine(
            [StreamChunk(content="x")], fail_at=0
        )
        spoken: List[str] = []
        result = generate_stream_sync(
            engine, _msgs(), model="m", on_sentence=spoken.append
        )
        assert engine.generate_calls == 1
        assert result["content"] == "generated fallback"
        assert spoken == []

    def test_mid_stream_failure_keeps_partial(self):
        engine = _ChunkEngine(
            [
                StreamChunk(content="Partial answer. "),
                StreamChunk(content="never reached"),
            ],
            fail_at=1,
        )
        spoken: List[str] = []
        result = generate_stream_sync(
            engine, _msgs(), model="m", on_sentence=spoken.append
        )
        assert engine.generate_calls == 0
        assert result["content"] == "Partial answer. "
        assert spoken == ["Partial answer."]

    def test_no_callback_skips_emitter(self):
        engine = _ChunkEngine(
            [StreamChunk(content="Hi."), StreamChunk(finish_reason="stop")]
        )
        result = generate_stream_sync(engine, _msgs(), model="m")
        assert result["content"] == "Hi."
