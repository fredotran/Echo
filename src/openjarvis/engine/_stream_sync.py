"""Synchronous bridge over the async ``stream_full`` engine API.

Voice channels need LLM tokens as they are produced, but agents and channel
handlers are synchronous. This module pumps ``engine.stream_full`` on a
shared background event loop and yields ``StreamChunk`` objects through a
plain iterator, so callers can react mid-generation (e.g. start TTS on the
first completed sentence instead of waiting for the whole reply).
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from openjarvis.core.types import Message
from openjarvis.engine._async_loop import AsyncLoopRunner
from openjarvis.engine._stubs import InferenceEngine, StreamChunk

logger = logging.getLogger(__name__)

_STREAM_LOOP: Optional[AsyncLoopRunner] = None
_STREAM_LOOP_LOCK = threading.Lock()


def _stream_loop() -> AsyncLoopRunner:
    """Return the shared background loop used by all sync stream consumers."""
    global _STREAM_LOOP
    if _STREAM_LOOP is None:
        with _STREAM_LOOP_LOCK:
            if _STREAM_LOOP is None:
                _STREAM_LOOP = AsyncLoopRunner("openjarvis-stream")
    return _STREAM_LOOP


def stream_full_sync(
    engine: InferenceEngine,
    messages: Sequence[Message],
    *,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    **kwargs: Any,
) -> Iterator[StreamChunk]:
    """Yield ``StreamChunk``s from ``engine.stream_full`` synchronously.

    The async stream runs on a shared background loop; chunks cross to the
    caller through an unbounded queue, so the pump keeps reading the HTTP
    response even while the caller is busy (e.g. playing audio). Breaking
    out of the iterator early cancels the pump and closes the stream.
    """
    chunks: "queue.Queue[tuple]" = queue.Queue()

    async def pump() -> None:
        agen = engine.stream_full(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        try:
            async for chunk in agen:
                chunks.put(("chunk", chunk))
            chunks.put(("end", None))
        except asyncio.CancelledError:
            # Caller went away (barge-in / early break): report a clean end.
            chunks.put(("end", None))
            raise
        except BaseException as exc:  # noqa: BLE001 - forwarded to caller
            chunks.put(("err", exc))
        finally:
            aclose = getattr(agen, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except BaseException:
                    pass

    future = _stream_loop().submit(pump())
    try:
        while True:
            kind, value = chunks.get()
            if kind == "chunk":
                yield value
            elif kind == "end":
                return
            else:
                raise value
    finally:
        if not future.done():
            future.cancel()


# -- sentence emission -------------------------------------------------------

# A sentence ends at terminal punctuation followed by whitespace (mirrors
# channels/voice.py and cli/_voice_chat.py).
_SENTENCE_END_RE = re.compile(r"[.!?…]+[\"'”’)\]]*\s+")
_ORDINAL_MARKER_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,2}$")
_THINK_TAG_RE = re.compile(r"<think>|</think>", re.IGNORECASE)
# Sentences longer than this are flushed at the last word boundary so TTS
# never waits on a paragraph; hard cap avoids unbounded buffering.
_MAX_SENTENCE_CHARS = 200
_MAX_SENTENCE_HARD_CHARS = 400
_TAG_CANDIDATES = ("<think>", "</think>")


class _ThinkFilter:
    """Streaming ``<think>…</think>`` remover tolerant of split tags.

    Buffers raw text and withholds a trailing fragment that could be the
    beginning of an incomplete tag, so ``<thi`` at a chunk boundary is never
    emitted as speech.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    @staticmethod
    def _incomplete_tag_start(text: str) -> int:
        """Index where a possibly-incomplete trailing tag starts, else -1."""
        lt = text.rfind("<")
        if lt == -1:
            return -1
        tail = text[lt:].lower()
        for tag in _TAG_CANDIDATES:
            if len(tail) < len(tag) and tag.startswith(tail):
                return lt
        return -1

    def feed(self, text: str, *, final: bool = False) -> str:
        """Consume *text* and return the portion safe to speak."""
        self._buf += text
        hold = -1 if final else self._incomplete_tag_start(self._buf)
        process_end = len(self._buf) if hold == -1 else hold
        chunk = self._buf[:process_end]
        self._buf = self._buf[process_end:]

        out: List[str] = []
        pos = 0
        for m in _THINK_TAG_RE.finditer(chunk):
            tag = m.group(0).lower()
            if self._in_think:
                if tag == "</think>":
                    self._in_think = False
                pos = m.end()
                continue
            out.append(chunk[pos : m.start()])
            if tag == "<think>":
                self._in_think = True
            pos = m.end()
        if not self._in_think:
            out.append(chunk[pos:])
        # When still inside a think block the remainder is reasoning — drop it.
        return "".join(out)


def _find_sentence_end(text: str) -> "Optional[re.Match]":
    """First sentence-end match in *text*, skipping ordered-list markers.

    The period of a ``1.`` ordinal at a line start is followed by
    whitespace, so the plain regex would cut there and emit the bare
    number as a sentence — the synthesizer then reads "one point" aloud
    as a standalone utterance. An ordinal is never a sentence end; the
    search resumes after it.
    """
    pos = 0
    while True:
        match = _SENTENCE_END_RE.search(text, pos)
        if match is None or not _ORDINAL_MARKER_RE.search(text[: match.start()]):
            return match
        pos = match.end()


class SentenceEmitter:
    """Turn a streamed token flow into sentences for a speech callback.

    ``feed`` accepts raw content chunks; each completed sentence (terminal
    punctuation + whitespace, overlong-sentence word-boundary flush, or
    ``flush`` at end-of-stream) is passed to ``on_sentence``. The callback
    returns ``False`` to stop the stream early (e.g. barge-in); ``emitted``
    counts delivered sentences so callers can tell whether audio already
    played.
    """

    def __init__(self, on_sentence: Callable[[str], bool]) -> None:
        self._on_sentence = on_sentence
        self._think = _ThinkFilter()
        self._sentence = ""
        self._stopped = False
        self.emitted = 0

    @property
    def stopped(self) -> bool:
        return self._stopped

    def feed(self, text: str) -> bool:
        """Consume a content chunk; returns False once the callback stops us."""
        if self._stopped or not text:
            return not self._stopped
        clean = self._think.feed(text)
        if clean:
            self._sentence += clean
            self._drain(final=False)
        return not self._stopped

    def flush(self) -> bool:
        """Emit any held-back tail (partial tag, final sentence)."""
        if self._stopped:
            return False
        clean = self._think.feed("", final=True)
        if clean:
            self._sentence += clean
        self._drain(final=True)
        return not self._stopped

    def _drain(self, *, final: bool) -> None:
        while True:
            match = _find_sentence_end(self._sentence)
            boundary = match.end() if match else -1
            if boundary == -1 and not final:
                # Force-flush overlong sentences so playback never stalls on
                # a paragraph without punctuation; hard-cut only past twice
                # the soft limit when no word boundary exists.
                if len(self._sentence) > _MAX_SENTENCE_CHARS:
                    space = self._sentence.rfind(" ", 0, _MAX_SENTENCE_CHARS)
                    if space > 0:
                        boundary = space + 1
                    elif len(self._sentence) > _MAX_SENTENCE_HARD_CHARS:
                        boundary = _MAX_SENTENCE_CHARS
            if boundary == -1:
                break
            sentence = self._sentence[:boundary].strip()
            self._sentence = self._sentence[boundary:].lstrip()
            if sentence and not self._emit(sentence):
                return
        if final:
            sentence = self._sentence.strip()
            self._sentence = ""
            if sentence:
                self._emit(sentence)

    def _emit(self, sentence: str) -> bool:
        self.emitted += 1
        try:
            result = self._on_sentence(sentence)
        except Exception:
            logger.exception("Sentence callback failed")
            result = True
        if result is False:
            self._stopped = True
            return False
        return True


def merge_tool_call_fragments(
    fragments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Assemble streaming tool_call fragments into ``generate()``-shaped calls.

    Fragments arrive as ``{"index", "id", "function": {"name", "arguments"}}``
    deltas; arguments may be split across chunks. The result matches the
    ``[{"id", "name", "arguments"}]`` list that ``generate()`` returns.
    """
    by_index: Dict[int, Dict[str, Any]] = {}
    for frag in fragments:
        if not isinstance(frag, dict):
            continue
        idx = frag.get("index", 0)
        entry = by_index.setdefault(idx, {"id": "", "name": "", "arguments": ""})
        if frag.get("id"):
            entry["id"] = frag["id"]
        fn = frag.get("function") or {}
        if fn.get("name"):
            entry["name"] = fn["name"]
        args = fn.get("arguments")
        if args:
            entry["arguments"] += (
                args if isinstance(args, str) else json.dumps(args)
            )
    return [
        {
            "id": entry["id"] or f"call_{idx}",
            "name": entry["name"],
            "arguments": entry["arguments"] or "{}",
        }
        for idx, entry in sorted(by_index.items())
    ]


def generate_stream_sync(
    engine: InferenceEngine,
    messages: Sequence[Message],
    *,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    on_sentence: Optional[Callable[[str], bool]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """``generate()``-shaped result built from a streamed response.

    Content tokens flow through a :class:`SentenceEmitter` when
    *on_sentence* is given, so speech can start before generation ends.
    Tool-call fragments are merged into the ``tool_calls`` list shape that
    ``generate()`` returns. If the stream fails before any sentence was
    emitted, falls back to a plain ``engine.generate()``; a mid-stream
    failure keeps the partial output rather than risk double-speaking.
    """
    emitter = SentenceEmitter(on_sentence) if on_sentence is not None else None
    content_parts: List[str] = []
    tool_fragments: List[Dict[str, Any]] = []
    usage: Dict[str, Any] = {}
    finish_reason = ""

    try:
        for chunk in stream_full_sync(
            engine,
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        ):
            if chunk.content:
                content_parts.append(chunk.content)
                if emitter is not None and not emitter.feed(chunk.content):
                    break
            if chunk.tool_calls:
                tool_fragments.extend(chunk.tool_calls)
            if chunk.usage:
                usage = dict(chunk.usage)
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
        if emitter is not None:
            emitter.flush()
    except Exception as exc:
        if emitter is None or emitter.emitted == 0:
            logger.warning(
                "Streaming generation failed before output; "
                "falling back to generate(): %s",
                exc,
            )
            return engine.generate(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        logger.warning(
            "Stream failed mid-generation; keeping partial output: %s", exc
        )

    result: Dict[str, Any] = {
        "content": "".join(content_parts),
        "usage": usage,
        "model": model,
        "finish_reason": finish_reason or "stop",
    }
    if tool_fragments:
        result["tool_calls"] = merge_tool_call_fragments(tool_fragments)
    return result


__all__ = [
    "SentenceEmitter",
    "generate_stream_sync",
    "merge_tool_call_fragments",
    "stream_full_sync",
]
