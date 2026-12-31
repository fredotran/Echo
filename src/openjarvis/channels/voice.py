"""VoiceChannel — always-on local voice assistant channel.

A hands-free channel: the microphone listens continuously for a wake word
(the assistant's name, "Hydro" by default), the utterance that follows is
transcribed locally and dispatched as a :class:`ChannelMessage`, and the
reply produced through the usual ``JarvisSystem.wire_channel`` path is
spoken back through the local TTS backend in :meth:`send`.

Because the processing loop, the agent call and the playback all run on the
channel's own thread, input is naturally gated while the assistant is busy;
frames captured while the assistant was speaking are additionally discarded
by timestamp so Hydro never answers its own voice.
"""

from __future__ import annotations

import logging
import os
import queue
import random
import re
import threading
import time
import uuid
from collections import deque
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from openjarvis.channels._stubs import (
    BaseChannel,
    ChannelHandler,
    ChannelMessage,
    ChannelStatus,
)
from openjarvis.core.config import VoiceChannelConfig
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.registry import ChannelRegistry

logger = logging.getLogger(__name__)

_INPUT_LEVEL_FULL_SCALE = 4000.0
_TRANSCRIPT_MAX_ENTRIES = 200
_OUTPUT_LEVEL_FULL_SCALE = 0.25
# Speech band edges (Hz): pitch/intonation, formants, sibilance/brilliance.
_BAND_EDGES_HZ = (300.0, 1400.0)


def _tone_metrics(samples: Any, sample_rate: int) -> tuple[tuple[float, float, float], float]:
    """Band energy ratios (low/mid/high, summing to ~1) and spectral centroid.

    The ratios are scale-free — they describe the tone, not the loudness —
    so the UI multiplies them by the level itself. ``samples`` is a float
    array normalized to [-1, 1].
    """
    import numpy as np

    empty = (0.0, 0.0, 0.0), 0.0
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size < 64:
        return empty
    magnitude = np.abs(np.fft.rfft(data * np.hanning(data.size))) ** 2
    magnitude[0] = 0.0  # drop DC
    total = float(magnitude.sum())
    if total <= 1e-9:
        return empty
    freqs = np.fft.rfftfreq(data.size, 1.0 / sample_rate)
    low_edge, high_edge = _BAND_EDGES_HZ
    low = float(magnitude[(freqs >= 60.0) & (freqs < low_edge)].sum() / total)
    mid = float(magnitude[(freqs >= low_edge) & (freqs < high_edge)].sum() / total)
    high = float(magnitude[freqs >= high_edge].sum() / total)
    centroid = float((magnitude * freqs).sum() / total / (sample_rate / 2))
    return (low, mid, high), round(min(1.0, centroid), 4)
# Replies are spoken sentence by sentence so playback starts after the first
# chunk instead of after the whole reply.
_MIN_SPEECH_CHUNK_CHARS = 20

# How long after the end of playback input stays ignored, so the tail of the
# assistant's own voice decaying in the room cannot trigger a new turn.
_POST_PLAYBACK_GATE_SECONDS = 0.4

# After a barge-in the reply was cut mid-sentence: only the acoustic tail of
# the aborted stream needs muting — the follow-up command must be heard from
# its first syllable, so the gate is much shorter than a full playback's.
_BARGE_TAIL_GATE_SECONDS = 0.15

# STT keyword barge-in (``barge_in_phrase`` set): playback-period audio is
# transcribed on this interval and the reply is cut only when the phrase is
# heard. The window must stay short enough that a quickly spoken phrase is
# still inside it at the next check, and short enough that the TTS bleed
# does not drown it out.
_BARGE_STT_INTERVAL_SECONDS = 1.0
# With no recent burst activity the mic only hears TTS bleed, so periodic
# checks drop to this slower safety-net cadence instead of transcribing
# Hydro's own voice every second.
_BARGE_STT_IDLE_INTERVAL_SECONDS = 3.0
_BARGE_STT_WINDOW_SECONDS = 2.0
_BARGE_STT_MIN_SECONDS = 0.8
_BARGE_STT_MIN_LEVEL = 300.0  # mean |int16 sample| below this is silence
# A burst counts as "recent speech" for this long after its last loud
# frame, keeping checks at the fast interval while the user is talking.
_BARGE_ACTIVITY_SECONDS = 2.0

# PCM writes to the output stream are sliced to this length so a barge-in
# is noticed within ~one slice instead of one generated chunk.
_SPEECH_WRITE_SECONDS = 0.1

# Sentinel closing an item's step queue once its producer is done.
_SPEECH_STEPS_END = object()

# Always-listening idle (``always_listening``): once the session is active,
# IDLE no longer waits for the wake word — sustained speech above the
# threshold for this long starts a turn directly. The window rejects
# clicks and bumps; it must stay below ``preroll_seconds`` so the speech
# onset is still buffered when the turn begins.
_IDLE_SPEECH_CONFIRM_SECONDS = 0.4

# Startup greeting (``startup_greeting``): Hydro says hello once the channel
# is up — one complete greeting picked at random from this pool.
_GREETING_PHRASES = (
    "Hello Sir. How can I help you?",
    "Good day, sir. What can I do for you?",
    "At your service, sir. How may I assist you?",
    "Hello, sir. What would you like to do?",
    "Good to see you, sir. How can I be of service?",
    "Sir, I'm ready. What do you need?",
    "Greetings, sir. Ready when you are — what can I do for you?",
    "Hello Sir. What may I do for you today?",
    "Yes, sir. How may I be of use?",
    "You rang, sir? What can I do for you?",
    "Ah, sir. Splendid timing — what do you need?",
    "Listening, sir. What shall we do?",
    "At once, sir. What's the matter?",
    "Good day. What may I sort out for you, sir?",
    "Sir. Always a pleasure — what can I do for you?",
    "Ready and listening, sir. What's the task?",
)

# Exit reply (``exit_phrase`` trigger): one of these farewells is picked at
# random unless ``exit_reply`` overrides it — same pattern as the greeting.
_FAREWELL_PHRASES = (
    "Goodbye, sir. Have a nice day.",
    "Very well. Until next time.",
    "Goodbye. Call me when you need me.",
    "Very good. Take care.",
    "Signing off. Have a great day.",
    "Until next time, sir.",
    "Goodbye for now.",
    "That is all. Have a pleasant day.",
    "Very good, sir. I'll be about my duties.",
    "Cheerio, sir. Do call if anything comes up.",
    "Right then. I'll keep the house in order.",
    "Farewell, sir. Mind how you go.",
    "As you wish. I'll be here.",
    "Splendid. Until you need me again.",
    "I'll take my leave, sir. Goodbye.",
    "So be it. You know where to find me.",
)

# Barge-in acknowledgement: one of these is picked at random when
# ``barge_in_ack`` is empty — the short "I'm listening" beat before the
# follow-up window opens. A configured string or list overrides.
_BARGE_ACK_PHRASES = (
    "Yes, sir?",
    "Go ahead, sir.",
    "I'm listening, sir.",
    "At your service.",
    "Right you are, sir.",
    "Tell me, sir.",
    "Very well, sir.",
    "Indeed, sir?",
)

# Dead-air filler (``tool_filler_seconds``): one of these is picked at
# random when a tool call leaves the turn silent — the "hmm, let me see"
# a human fills the check-it-and-come-back gap with. Short on purpose:
# the real answer must never wait long behind the beat.
_TOOL_FILLER_PHRASES = (
    "One moment, sir.",
    "Bear with me.",
    "Let me check that.",
    "Hmm — looking into it.",
    "Right, checking now.",
    "Just a moment.",
    "On it — one second.",
    "Let me see.",
)

# Tools whose execution is part of the reply pipeline itself rather than
# visible work — a filler for those would narrate the machinery.
_FILLER_SKIP_TOOLS = frozenset({"think", "llm", "text_to_speech"})

# Fixed-interval checks alone mostly transcribe Hydro's own voice: the mic
# hears the TTS bleed for the whole reply, so the absolute floor above
# cannot isolate the user. _BargeBurstGate tracks a slow EMA of the bleed
# level and fires one extra check just after a louder burst — the user
# talking — ends.
_BARGE_BASELINE_SEED_FRAMES = 10  # ~0.8 s at 80 ms frames
_BARGE_BASELINE_ALPHA = 0.05  # EMA step per frame (~1.6 s time constant)
_BARGE_BURST_FACTOR = 1.8  # burst: level > max(factor, +margin) x baseline
_BARGE_BURST_MARGIN = 600.0
_BARGE_BURST_MIN_FRAMES = 2  # ~160 ms of loud frames confirms a burst
_BARGE_BURST_QUIET_SECONDS = 0.3  # burst ends after this much non-loud audio
_BARGE_BURST_MAX_SECONDS = 2.5  # fire mid-burst past this duration


def _pcm_mean_abs(pcm: bytes) -> float:
    """Mean |int16 sample| — cheap energy measure for level gating."""
    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.abs(samples).mean())


def _pcm_has_level(pcm: bytes, min_mean_abs: float) -> bool:
    """Cheap energy gate so silent windows are never sent to the STT."""
    return _pcm_mean_abs(pcm) >= min_mean_abs


class _BargeBurstGate:
    """Flags the end of a user-speech burst above the TTS bleed level.

    ``feed`` consumes one PCM frame and returns True a single time per
    burst — ``_BARGE_BURST_QUIET_SECONDS`` after the last loud frame, or at
    ``_BARGE_BURST_MAX_SECONDS`` when the burst keeps going. Until the
    baseline is seeded (~``_BARGE_BASELINE_SEED_FRAMES`` frames), nothing
    counts as loud and the periodic checks carry detection on their own.
    """

    def __init__(self) -> None:
        self._baseline = 0.0
        self._seed: Optional[List[float]] = []
        self._loud_streak = 0
        self._last_loud_at = 0.0
        self._first_loud_at = 0.0
        self._burst_active = False
        self._burst_fired = False

    @property
    def seeded(self) -> bool:
        """False during the first ~0.8 s while the baseline is estimated."""
        return self._seed is None

    def seconds_since_loud(self, now: float) -> float:
        """Seconds since the last above-baseline frame (``inf`` before any)."""
        if self._last_loud_at <= 0:
            return float("inf")
        return now - self._last_loud_at

    def feed(self, pcm: bytes, now: float) -> bool:
        """Consume one frame; True when a burst check is due."""
        level = _pcm_mean_abs(pcm)

        if self._seed is not None:
            self._seed.append(level)
            if len(self._seed) == _BARGE_BASELINE_SEED_FRAMES:
                self._seed.sort()
                # Lower quartile of the seed: robust to the user already
                # talking during the first moments of playback.
                self._baseline = self._seed[len(self._seed) // 4]
                self._seed = None
            return False

        loud = level > max(
            self._baseline * _BARGE_BURST_FACTOR,
            self._baseline + _BARGE_BURST_MARGIN,
        )
        if loud:
            if now - self._last_loud_at > _BARGE_BURST_QUIET_SECONDS:
                # First loud frame after a quiet gap: a new burst candidate.
                self._loud_streak = 0
                self._burst_active = False
                self._burst_fired = False
                self._first_loud_at = now
            self._loud_streak += 1
            self._last_loud_at = now
            if not self._burst_active and self._loud_streak >= _BARGE_BURST_MIN_FRAMES:
                self._burst_active = True
        else:
            # Only non-burst frames may move the baseline, so the user's own
            # voice cannot inflate the reference it is measured against.
            self._baseline += (level - self._baseline) * _BARGE_BASELINE_ALPHA

        if not self._burst_active or self._burst_fired:
            return False
        if (
            now - self._last_loud_at >= _BARGE_BURST_QUIET_SECONDS
            or now - self._first_loud_at >= _BARGE_BURST_MAX_SECONDS
        ):
            self._burst_fired = True
            return True
        return False


# Spoken answers accepted for tool confirmations. A refusal is checked first
# so "no, don't" can never be read as an approval; anything else — silence,
# timeout, off-topic speech — fails closed.
_CONFIRM_NO = re.compile(
    r"\b(?:no|nope|nah|cancel|deny|denied|negative|stop|never|don'?t)\b",
    re.IGNORECASE,
)
_CONFIRM_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|confirm|confirmed|ok(?:ay)?|go ahead|do it|"
    r"approve|approved|sure|oui|si|d'?accord|vas-y|confirmé)\b",
    re.IGNORECASE,
)


class VoiceState(str, Enum):
    """States of the always-on voice loop."""

    IDLE = "idle"  # listening for the wake word
    LISTENING = "listening"  # recording the utterance after a detection
    PROCESSING = "processing"  # transcribing / waiting for the agent
    SPEAKING = "speaking"  # playing back the reply
    MUTED = "muted"
    ERROR = "error"


_SPEECH_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+")
_ORDINAL_BEFORE_RE = re.compile(r"(?:^|\s)\d{1,2}$")


def _sentence_pieces(text: str) -> List[str]:
    """Split *text* at sentence ends, skipping enumeration ordinals.

    A small integer immediately followed by a period ("1.", "12.") is
    almost always a list ordinal, not the end of a sentence — splitting
    there reads "one point" aloud as a standalone utterance. The cost of
    a false negative is mild by comparison: a real sentence ending with
    a small integer simply glues into the next one and plays as a single
    utterance.
    """
    pieces: List[str] = []
    start = 0
    for match in _SPEECH_SENTENCE_END.finditer(text):
        if _ORDINAL_BEFORE_RE.search(text[: match.start()]):
            continue
        piece = text[start : match.end()].strip()
        if piece:
            pieces.append(piece)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def split_for_speech(text: str) -> List[str]:
    """Split a reply into sentence-sized chunks for incremental playback."""
    chunks: List[str] = []
    pending = ""
    for sentence in _sentence_pieces(text.strip()):
        pending = f"{pending} {sentence}".strip()
        if len(pending) >= _MIN_SPEECH_CHUNK_CHARS:
            chunks.append(pending)
            pending = ""
    if pending:
        chunks.append(pending)
    return chunks or [text]


def _split_oversized(chunk: str, max_chars: int) -> List[str]:
    """Split *chunk* at clause boundaries until each piece fits *max_chars*.

    ``split_for_speech`` only breaks on sentence punctuation, so a single
    long sentence can still exceed the TTS backend's per-call token budget
    — Pocket TTS then warns about skipped words and may fail to reach EOS.
    Pieces are cut after the last clause punctuation inside the window,
    else after the last space, else hard-cut. ``max_chars <= 0`` disables
    splitting.
    """
    if max_chars <= 0:
        return [chunk]
    pieces: List[str] = []
    rest = chunk.strip()
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = max(
            (m.end() for m in re.finditer(r"[,;:—–]\s", window)),
            default=0,
        )
        if cut <= 0:
            space = window.rfind(" ")
            cut = space + 1 if space > 0 else max_chars
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return pieces or [chunk]


def _flatten_markdown_tables(text: str) -> str:
    """Rewrite markdown table rows as speakable lines.

    A ``| a | b |`` row carries no sentence punctuation, so a whole
    comparison table reaches TTS as one giant unbreakable chunk — the
    upstream text chunker then overruns its token budget and generation
    can fail without EOS. Each row becomes ``cell, cell, cell.`` so the
    sentence splitter keeps rows separate, and ``|---|`` separator rows
    are dropped entirely. Runs while newlines are still intact.
    """
    out: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if (
            stripped.startswith("|")
            and stripped.endswith("|")
            and len(stripped) > 1
        ):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                continue  # |---|---| separator row
            spoken = ", ".join(c for c in cells if c)
            if spoken:
                out.append(spoken + ".")
        else:
            out.append(line)
    return "\n".join(out)


_UNIT_WORDS = {
    # abbreviation -> (singular, plural). English-only, conservative: every
    # entry is unambiguous when directly preceded by a quantity. Excluded on
    # purpose: "l" (letter collision), "in"/"ft" (word collision/irregular).
    "tbsp": ("tablespoon", "tablespoons"),
    "tsp": ("teaspoon", "teaspoons"),
    "oz": ("ounce", "ounces"),
    "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"),
    "kg": ("kilogram", "kilograms"),
    "g": ("gram", "grams"),
    "mg": ("milligram", "milligrams"),
    "ml": ("milliliter", "milliliters"),
    "cl": ("centiliter", "centiliters"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
}
# Number-adjacent unit abbreviations. Case-sensitive on purpose: lowercase
# is how recipes write units, and it keeps "5G" (cellular) or "Go" out of
# the blast radius. The space after the quantity is optional ("250ml").
_UNIT_RE = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?(?:/\d+)?)\s*"
    r"(tbsp|tsp|lbs|lb|oz|kg|mg|ml|cl|km|cm|mm|g)\b"
)
_DEGREES_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*°\s*([CFcf])\b")


def _quantity_is_singular(quantity: str) -> bool:
    try:
        if "/" in quantity:
            num, den = quantity.split("/", 1)
            return float(num) / float(den) == 1.0
        return float(quantity.replace(",", ".")) == 1.0
    except (ValueError, ZeroDivisionError):
        return False


def _verbalize_units(text: str) -> str:
    """Expand measurement abbreviations a voice must not read literally.

    ``2 tbsp`` -> ``2 tablespoons``, ``350°F`` -> ``350 degrees Fahrenheit``.
    Only fires when a quantity directly precedes the unit, so plain prose
    ("the ml label" without a number) is untouched — and even then the
    expansion is English-only.
    """

    def expand_unit(match: re.Match) -> str:
        quantity, unit = match.group(1), match.group(2)
        singular, plural = _UNIT_WORDS[unit]
        word = singular if _quantity_is_singular(quantity) else plural
        return f"{quantity} {word}"

    def expand_degrees(match: re.Match) -> str:
        quantity, letter = match.group(1), match.group(2).upper()
        scale = "Celsius" if letter == "C" else "Fahrenheit"
        return f"{quantity} degrees {scale}"

    text = _UNIT_RE.sub(expand_unit, text)
    return _DEGREES_RE.sub(expand_degrees, text)


_LIST_ITEM_RE = re.compile(r"^\s*(?:[-+*•]|\d{1,2}[.)])\s+(.*)$")


def _list_item_text(line: str) -> Optional[str]:
    """Item text when *line* is a markdown list entry, else None.

    Bullet (``-``/``*``/``+``/``•``) and ordered (``1.``/``2)``) markers
    both count; a leading task-list checkbox is dropped. The trailing
    sentence period is stripped so items can rejoin a single enumeration
    without reading "point" after every entry.
    """
    match = _LIST_ITEM_RE.match(line)
    if not match:
        return None
    item = re.sub(r"^\[[ xX]\]\s+", "", match.group(1)).strip()
    return item.rstrip(".") or None


def _flatten_lists(text: str) -> str:
    """Rewrite runs of markdown list lines as one spoken enumeration.

    ``- alpha\\n- beta\\n- gamma`` becomes ``alpha, beta, gamma.`` — the
    commas give the synthesizer natural breaths and the terminal period
    makes the group a sentence the splitter can pause after, instead of
    markers read aloud ("one point") or items glued into a breathless
    run-on by the whitespace collapse. A lone item simply loses its
    marker and gains the period every spoken sentence needs. Blank lines
    and ordinary lines close the group, so two separated lists stay two
    sentences. Runs while newlines are still intact.
    """
    out: List[str] = []
    items: List[str] = []

    def flush() -> None:
        if items:
            out.append(", ".join(items) + ".")
            items.clear()

    for line in text.split("\n"):
        item = _list_item_text(line)
        if item is None:
            flush()
            out.append(line)
        else:
            items.append(item)
    flush()
    return "\n".join(out)


def speakable_text(text: str) -> str:
    """Strip markup that must not be read aloud (markdown, code, links)."""
    text = re.sub(r"```[^\n]*\n?.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "lien", text)
    # Horizontal-rule lines ("---", "***") — decoration, nothing to say.
    # Before the list flattening so "- - -" is never read as a list item.
    text = re.sub(r"(?m)^\s*[-*_]\s*([-*_]\s*){2,}$", "", text)
    text = _flatten_markdown_tables(text)
    text = _flatten_lists(text)
    # Headings and quotes at line starts — but never hyphens inside words
    # ("est-il" must survive). List markers are already gone by here.
    text = re.sub(r"(?m)^\s*[#>]+\s+", "", text)
    text = re.sub(r"[*_]+", "", text)
    text = re.sub(r"\s+", " ", text)
    text = _verbalize_units(text)
    return text.strip()


class _PcmOutput:
    """One PortAudio output stream shared by the whole voice session.

    Opening and closing an ``sd.OutputStream`` per sentence makes the
    driver emit a start/stop transient at every boundary — heard as a
    stutter right after each phrase or pause — and every reopen pays a
    fresh device negotiation. The stream is therefore kept for the
    session: ``stop()`` pauses it between replies (the buffered tail
    still drains), ``abort()`` discards the buffer on barge-in, and the
    next ``write`` restarts it in ~0 ms. Inter-sentence pauses are
    written as silence so the stream never starves mid-reply.
    """

    def __init__(self, device: Any = None) -> None:
        self._device = device
        self._stream: Any = None
        self._sample_rate = 0
        # True while the stream object is kept but PortAudio-stopped —
        # set by stop()/abort(), cleared by the next _ensure restart.
        self._stopped = False
        # The speech worker writes from its own thread while send()/
        # disconnect() may close or abort the stream concurrently.
        self._lock = threading.RLock()

    def _ensure(self, sample_rate: int) -> Any:
        import numpy as np
        import sounddevice as sd

        with self._lock:
            if self._stream is None:
                try:
                    self._stream = sd.OutputStream(
                        samplerate=sample_rate,
                        channels=1,
                        dtype="float32",
                        device=self._device,
                        latency="low",
                    )
                except Exception:
                    # A few host APIs/devices reject the low-latency hint —
                    # fall back to the driver's default buffer sizing.
                    self._stream = sd.OutputStream(
                        samplerate=sample_rate,
                        channels=1,
                        dtype="float32",
                        device=self._device,
                    )
                self._stream.start()
                self._sample_rate = sample_rate
                self._stopped = False
                # Prime the fresh stream with ~50 ms of silence: opening a
                # new PortAudio stream can emit a start pop on some drivers
                # (codec unmute / buffer prime) right as the first real
                # samples play — absorb it under silence instead.
                self._stream.write(np.zeros(int(sample_rate * 0.05), dtype="float32"))
            elif sample_rate != self._sample_rate:
                self._close_locked()
                return self._ensure(sample_rate)
            elif self._stopped:
                try:
                    self._stream.start()
                except Exception:
                    self._close_locked()
                    return self._ensure(sample_rate)
                self._stopped = False
            return self._stream

    def write(
        self,
        pcm: Any,
        sample_rate: int,
        abort_event: Optional[threading.Event] = None,
    ) -> None:
        """Write one float32 mono PCM chunk to the shared stream.

        The abort flag is re-checked after ``_ensure`` because opening the
        stream writes ~50 ms of priming silence first — a barge-in landing
        during that prime must still stop the chunk itself.
        """
        if pcm is None or len(pcm) == 0:
            return
        import numpy as np

        stream = self._ensure(sample_rate)
        if abort_event is not None and abort_event.is_set():
            return
        with self._lock:
            stream.write(np.asarray(pcm, dtype=np.float32))

    def silence(
        self, seconds: float, abort_event: Optional[threading.Event] = None
    ) -> None:
        """Pause for *seconds* without dropping the open stream.

        With a live stream this writes silence frames in ~50 ms slices so
        PortAudio never underruns, while the abort flag is still checked
        every slice for a responsive barge-in. With no stream open — or a
        stopped one between replies — it degrades to a plain abort-aware
        wait (same as dead air) instead of restarting the stream just to
        play silence.
        """
        if seconds <= 0:
            return
        with self._lock:
            stream = self._stream
            rate = self._sample_rate
            stopped = self._stopped
        if stream is None or stopped:
            if abort_event is not None:
                abort_event.wait(seconds)
            return
        import numpy as np

        remaining = seconds
        slice_s = 0.05
        while remaining > 0 and not (abort_event is not None and abort_event.is_set()):
            span = min(slice_s, remaining)
            self.write(
                np.zeros(int(rate * span), dtype="float32"),
                rate,
                abort_event,
            )
            remaining -= span

    def stop(self) -> None:
        """Pause playback but keep the stream negotiated.

        ``Pa_StopStream`` drains the buffered tail before returning, so
        the end of a reply still plays out; the next ``write`` restarts
        the stream in ~0 ms instead of paying a fresh PortAudio open plus
        priming silence on every turn.
        """
        with self._lock:
            stream = self._stream
            if stream is not None and not self._stopped:
                try:
                    stream.stop()
                    self._stopped = True
                except Exception:
                    pass

    def abort(self) -> None:
        """Discard buffered audio at once but keep the stream (barge-in).

        ``Pa_AbortStream`` drops pending buffers immediately — the cut is
        instant — and leaves the stream stopped; the next ``write`` pays
        only a ``start()`` instead of a full reopen + prime.
        """
        with self._lock:
            stream = self._stream
            if stream is None:
                return
            try:
                stream.abort()
            except Exception:
                # Couldn't abort cleanly — release the stream entirely so
                # the next write reopens it from scratch.
                self._stream = None
                self._sample_rate = 0
                self._stopped = False
                for call in (stream.abort, stream.close):
                    try:
                        call()
                    except Exception:
                        pass
                return
            self._stopped = True

    def close(self) -> None:
        """Stop and release the stream after the buffered tail plays out."""
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        stream, self._stream = self._stream, None
        self._sample_rate = 0
        self._stopped = False
        if stream is not None:
            for call in (stream.stop, stream.close):
                try:
                    call()
                except Exception:
                    pass


@ChannelRegistry.register("voice")
class VoiceChannel(BaseChannel):
    """Always-on wake-word voice channel running fully on the local machine.

    Parameters
    ----------
    bus:
        Optional event bus for publishing channel events.
    config:
        The full ``JarvisConfig``. STT/TTS backends are resolved from it
        lazily through the usual discovery helpers.
    voice_config:
        Overrides ``config.channel.voice`` when given explicitly.
    capture, wake_backend, stt_backend, tts_backend:
        Injectable dependencies, primarily for tests. When omitted they are
        built from the configuration on first use.
    """

    channel_id = "voice"

    def __init__(
        self,
        *,
        bus: Optional[EventBus] = None,
        config: Any = None,
        voice_config: Optional[VoiceChannelConfig] = None,
        capture: Any = None,
        wake_backend: Any = None,
        stt_backend: Any = None,
        tts_backend: Any = None,
    ) -> None:
        self._bus = bus
        self._config = config
        if voice_config is not None:
            self._voice_cfg = voice_config
        elif config is not None:
            self._voice_cfg = config.channel.voice
        else:
            self._voice_cfg = VoiceChannelConfig()

        self._capture = capture
        self._wake_backend = wake_backend
        self._stt_backend = stt_backend
        self._tts_backend = tts_backend
        self._tts_attempted: set = set()

        self._handlers: List[ChannelHandler] = []
        self._status = ChannelStatus.DISCONNECTED
        self._state = VoiceState.IDLE
        self._input_level = 0.0
        self._output_level = 0.0
        self._input_bands: list[float] = [0.0, 0.0, 0.0]
        self._output_bands: list[float] = [0.0, 0.0, 0.0]
        self._input_tone = 0.0
        self._output_tone = 0.0
        self._last_user_text = ""
        self._last_assistant_text = ""
        from openjarvis.channels.voice_tasks import VoiceTaskBoard

        self._tasks = VoiceTaskBoard(bus)
        # In-memory only, for the debug overlay; never written to disk.
        self._transcript: deque = deque(maxlen=_TRANSCRIPT_MAX_ENTRIES)
        self._transcript_seq = 0
        self._transcript_lock = threading.Lock()
        self._connected_at = 0.0
        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._start_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._playback_lock = threading.Lock()
        self._wake_lock = threading.RLock()
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        # Shared PortAudio stream for all spoken audio: one stream per reply
        # (and across LLM-streamed sentences) instead of one per sentence —
        # stream open/close transients were heard as stutters at boundaries.
        self._speech_out = _PcmOutput(device=self._voice_cfg.output_device or None)

        # Speech pipeline: every speak request becomes an item carrying a
        # step queue. A single producer thread synthesizes items in order —
        # handing each to the playback worker as soon as it is picked up,
        # then filling its step queue — while the worker only consumes
        # ready steps. Synthesis therefore runs as far ahead of playback as
        # the TTS backend allows (with Pocket TTS at voice_speed != 1.0 that
        # is a whole-utterance WSOLA stretch per sentence, which used to
        # stall every phrase boundary) without ever running two generations
        # at once. Items carry a done Event so synchronous callers (_speak,
        # tool confirmation) can wait; an epoch counter invalidates
        # queued/synthesizing audio after a barge-in.
        self._speech_items: "queue.Queue" = queue.Queue()  # awaiting synthesis
        self._speech_ready: "queue.Queue" = queue.Queue()  # ready to play
        self._speech_cond = threading.Condition()
        self._speech_inflight = 0
        self._speech_epoch = 0
        self._speech_seq = 0
        self._speech_stop = threading.Event()
        self._speech_thread_lock = threading.Lock()
        self._speech_producer: Optional[threading.Thread] = None
        self._speech_worker: Optional[threading.Thread] = None

        # Barge-in state: while SPEAKING, a dedicated thread feeds mic frames
        # to the wake detector; a detection sets _speak_abort and the
        # playback loops stop at their next chunk boundary.
        self._speak_abort = threading.Event()
        self._interrupted_at = 0.0
        # Set by the barge-in listener when an exit phrase is heard during
        # playback — consumed by the reply/greeting finally to shut down
        # instead of opening the follow-up window.
        self._exit_during_playback = False
        self._barge_thread: Optional[threading.Thread] = None
        self._barge_stop = threading.Event()
        self._barge_started_at = 0.0

        # Echo-suppression memory: the text currently hitting the speakers
        # plus normalized text of recently finished items with their
        # playback-end timestamps. The assistant knows exactly what it is
        # saying — a trigger phrase (or a whole utterance) transcribed back
        # off the speakers is refused when it appears here, so reading
        # "say hydro out to exit" aloud no longer shuts the channel down.
        # Written by the playback worker (_play_item — serialized, so one
        # "now playing" slot suffices), read by the barge listener and the
        # turn path.
        self._spoken_lock = threading.Lock()
        self._spoken_now: Optional[str] = None
        self._spoken_recent: deque = deque(maxlen=64)

        self._input_gate_until = 0.0
        frame_seconds = 0.08  # 1280 samples at 16 kHz
        self._frame_seconds = frame_seconds
        self._preroll: deque = deque(
            maxlen=max(1, int(self._voice_cfg.preroll_seconds / frame_seconds))
        )
        self._utterance: List[bytes] = []
        self._utterance_started_at = 0.0
        self._speech_started = False
        self._silence_frames = 0
        # Semantic end-of-turn (Smart Turn): lazily built detector plus the
        # pause length at which the next evaluation is due. Inference runs
        # inside the voice loop thread — frames keep queueing meanwhile —
        # so there is no concurrency with frame feeding to guard against.
        self._eot: Optional[Any] = None
        self._eot_next_eval = 0.0
        self._eot_broken_turn = False
        self._eot_complete_pending = False
        self._follow_up = False
        self._follow_up_barged = False
        self._turn_barged = False
        # ``always_listening``: the wake word only activates the session —
        # the first _begin_listening flips this and IDLE switches from
        # wake-word gating to plain speech detection until disconnect.
        self._session_active = False
        self._idle_speech_frames = 0
        # ``startup_greeting`` defers to the first wake-word detection of the
        # session: "Hydro" is answered by a greeting, then listening starts.
        self._greeting_pending = False

        # Progressive speech: while an utterance is being handled this holds
        # a callable that speaks each LLM-streamed sentence as it completes.
        # ``wire_channel`` picks it up via ``getattr(channel, "sentence_callback")``
        # and passes it to ``system.ask(on_sentence=...)``; None = blocking reply.
        self.sentence_callback: Optional[Callable[[str], bool]] = None

        # Tool-confirmation hook: ``wire_channel`` picks this up like
        # sentence_callback and routes it into ``system.ask`` so gated tools
        # (requires_confirmation or [security] confirm_tools) ask aloud
        # yes/no instead of auto-approving or failing closed. It runs on the
        # voice thread while the agent loop is blocked inside the handler —
        # the microphone is free because the main loop is inside
        # ``_handle_utterance`` and no barge listener runs in PROCESSING.
        self.confirm_callback: Optional[Callable[[str], bool]] = self._confirm_tool_call
        self._confirm_lock = threading.Lock()

        # Dead-air fillers: TOOL_CALL_START arms a timer; if it fires while
        # the turn is still silent, one filler beat plays. The counter
        # tracks overlapping calls so the timers are only cancelled once
        # every parallel call has ended; ``_filler_spoken`` caps the noise
        # at one beat per turn (reset in ``_handle_utterance``). Events are
        # only relevant while a voice turn is being processed — background
        # managed-agent ticks also publish them, so arming gates on the
        # PROCESSING state and firing re-checks it.
        self._filler_lock = threading.Lock()
        self._filler_timers: List[threading.Timer] = []
        self._filler_running = 0
        self._filler_spoken = False
        if bus is not None:
            bus.subscribe(EventType.TOOL_CALL_START, self._on_tool_fill_start)
            bus.subscribe(EventType.TOOL_CALL_END, self._on_tool_fill_end)

        # Exit phrase (``exit_phrase``): set when the shutdown command is
        # heard — owners poll ``exit_requested`` (the hydro CLI does) or
        # assign ``on_exit`` to react on the voice thread.
        self.exit_requested = threading.Event()
        self.on_exit: Optional[Callable[[], None]] = None

    # -- connection lifecycle ---------------------------------------------------

    def connect(self) -> None:
        """Start the always-on listening thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        from pathlib import Path

        from openjarvis.cli.hydro_cmd import _is_hydro_process, _pid_alive

        lock = Path.home() / ".openjarvis" / "hydro.lock"
        try:
            pid = int(lock.read_text().strip())
        except (OSError, ValueError):
            pid = -1
        if (
            pid > 0 and pid != os.getpid()
            and _pid_alive(pid) and _is_hydro_process(pid)
        ):
            logger.warning(
                "Voice channel unavailable: Hydro already runs as pid %s", pid
            )
            self._status = ChannelStatus.ERROR
            self._state = VoiceState.ERROR
            return
        self._stop_event.clear()
        self._speech_stop.clear()
        self.exit_requested.clear()
        self._started_event.clear()
        self._start_error = None
        self._status = ChannelStatus.CONNECTING
        self._state = VoiceState.IDLE
        self._session_active = False
        self._idle_speech_frames = 0
        self._greeting_pending = self._voice_cfg.startup_greeting
        self._thread = threading.Thread(
            target=self._run, name="voice-channel", daemon=True
        )
        self._thread.start()
        if not self._started_event.wait(timeout=15):
            self._status = ChannelStatus.ERROR
            self._state = VoiceState.ERROR
            logger.error("Voice channel startup timed out")
            return
        if self._start_error is not None:
            self._status = ChannelStatus.ERROR
            logger.error("Voice channel failed to start: %s", self._start_error)
        else:
            self._connected_at = time.monotonic()

    def disconnect(self) -> None:
        """Stop listening and release the microphone."""
        self._stop_event.set()
        self._speech_stop.set()
        self._speak_abort.set()
        self._cancel_tool_fillers()
        self._stop_barge_listener()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        self._speech_out.abort()
        producer = self._speech_producer
        if producer is not None and producer.is_alive():
            producer.join(timeout=2)
        worker = self._speech_worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2)
        # abort() keeps the stream negotiated now — release it for real
        # once the workers are done (the worker's own finally also closes,
        # this covers the case where it never ran).
        self._speech_out.close()
        self._thread = None
        self._status = ChannelStatus.DISCONNECTED
        self._input_level = 0.0
        self._output_level = 0.0
        self._input_bands = [0.0, 0.0, 0.0]
        self._output_bands = [0.0, 0.0, 0.0]
        self._input_tone = 0.0
        self._output_tone = 0.0
        self._connected_at = 0.0

    def ui_snapshot(self) -> dict:
        """Return local voice state and levels, never raw audio."""
        return {
            "state": self._state.value,
            "channel_status": self._status.value,
            "input_level": round(self._input_level, 4),
            "output_level": round(self._output_level, 4)
            if self._state == VoiceState.SPEAKING else 0.0,
            "input_bands": list(self._input_bands),
            "output_bands": list(self._output_bands),
            "input_tone": self._input_tone,
            "output_tone": self._output_tone,
            "session_active": self._session_active,
            "assistant_name": self._voice_cfg.assistant_name,
            "last_user_text": self._last_user_text,
            "last_assistant_text": self._last_assistant_text,
            "exit_requested": self.exit_requested.is_set(),
            "uptime_s": round(time.monotonic() - self._connected_at, 1)
            if self._connected_at else 0.0,
        }

    def debug_snapshot(self) -> dict:
        """Return the UI snapshot plus the recent in-memory transcript."""
        with self._transcript_lock:
            transcript = list(self._transcript)
        return {**self.ui_snapshot(), "transcript": transcript}

    def tasks_snapshot(self) -> dict:
        """Return the UI snapshot plus the work started by voice requests."""
        return {**self.ui_snapshot(), "tasks": self._tasks.snapshot()}

    def configure_coder_tasks(self, dispatcher: Any, manager: Any) -> None:
        self._tasks.configure_coder(dispatcher, manager)
        self._managed_agent_hotwords = (
            "Agent Coder, Agent Wolf, Agent Sherlock, Agent Devin, Devin"
        )

    def coder_task_action(self, task_id: str, action: str) -> dict:
        return self._tasks.coder_action(task_id, action)

    def _record_transcript(self, role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        with self._transcript_lock:
            self._transcript_seq += 1
            self._transcript.append({
                "id": self._transcript_seq,
                "role": role,
                "text": text,
                "time": time.time(),
            })

    def _meter_input(self, pcm: bytes) -> float:
        import numpy as np

        from openjarvis.speech.capture import pcm_rms

        rms = pcm_rms(pcm)
        self._input_level = min(1.0, rms / _INPUT_LEVEL_FULL_SCALE)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        bands, self._input_tone = _tone_metrics(samples, 16000)
        floor = min(1.0, self._input_level / 0.03)  # fade bands out near silence
        self._input_bands = [round(band * floor, 4) for band in bands]
        return rms

    # -- send / receive --------------------------------------------------------

    def send(
        self,
        channel: str,
        content: str,
        *,
        conversation_id: str = "",
        metadata: Dict[str, Any] | None = None,
    ) -> bool:
        """Speak *content* through the local TTS backend. Returns True on success.

        There is a single audio output for this channel, so the destination
        identifier is ignored. Playback is serialized: concurrent callers
        (the voice loop, notifications) wait for the ongoing utterance.
        """
        if not content or not content.strip():
            return True
        if self._status != ChannelStatus.CONNECTED:
            # Speaking only makes sense while the channel runs; this also
            # keeps contract tests on unconnected channels silent.
            return False
        self._last_assistant_text = content
        # When the LLM streamed its reply, sentences were already spoken
        # through sentence_callback during ask() — skip re-speaking, but
        # keep the bookkeeping (gates, events, barge-in ack) below.
        audio_streamed = bool((metadata or {}).get("streamed_audio"))
        with self._playback_lock:
            # A barge-in during streaming sets the abort flag before send()
            # runs; capture it before clearing so the turn still counts as
            # interrupted (acknowledgement + short follow-up window).
            was_aborted = audio_streamed and self._speak_abort.is_set()
            self._set_state(VoiceState.SPEAKING)
            self._speak_abort.clear()
            self._start_barge_listener()
            try:
                if not audio_streamed:
                    self._speak(content)
                # Streamed sentences were queued during ask() and may still
                # be playing (or waiting in the speech pipeline): the input
                # gate and the barge-in acknowledgement must only run once
                # the last queued sentence has actually finished.
                self._wait_speech_idle()
                ok = True
            except Exception:
                logger.exception("Voice playback failed")
                ok = False
            finally:
                interrupted = was_aborted or self._speak_abort.is_set()
                self._stop_barge_listener()
                # An exit phrase heard during playback shuts the channel
                # down right away — no ack, no follow-up window.
                if interrupted and self._exit_during_playback:
                    self._exit_during_playback = False
                    self._handle_exit_command()
                    return ok
                # A barge-in earns a short spoken acknowledgement before the
                # follow-up window opens — only on the voice thread, where
                # _after_turn will actually start listening again. The barge
                # listener is re-armed so a second wake word can cut the ack.
                ack = self._barge_ack_text()
                ack_spoken = False
                if (
                    interrupted
                    and ack
                    and self._voice_cfg.follow_up_seconds > 0
                    and not self._stop_event.is_set()
                    and threading.current_thread() is self._thread
                ):
                    self._speak_abort.clear()
                    # A human beat between cutting the reply and answering —
                    # without it the ack lands on the interrupted sentence's
                    # tail and sounds rushed. wait() returns True when
                    # shutdown was requested during the pause: skip the ack.
                    delay = float(
                        getattr(
                            self._voice_cfg,
                            "barge_in_ack_delay_seconds",
                            0.0,
                        )
                        or 0.0
                    )
                    if delay <= 0 or not self._stop_event.wait(delay):
                        self._start_barge_listener()
                        # The ack plays after the abort, so the post-playback
                        # gate below must be anchored to ITS end — gating from
                        # _interrupted_at left the ack's own tail ungated and
                        # Parakeet could transcribe "Yes, sir?" into the
                        # follow-up utterance (Hydro answering itself).
                        ack_spoken = True
                        try:
                            self._speak(
                                ack,
                                pitch_semitones=float(
                                    getattr(
                                        self._voice_cfg,
                                        "barge_in_ack_semitones",
                                        0.0,
                                    )
                                    or 0.0
                                ),
                            )
                        except Exception:
                            logger.debug(
                                "Barge-in acknowledgement failed", exc_info=True
                            )
                        finally:
                            self._stop_barge_listener()
                            self._speak_abort.clear()
                # The exit phrase may also have cut the acknowledgement
                # itself — same shutdown path as above.
                if self._exit_during_playback:
                    self._exit_during_playback = False
                    self._handle_exit_command()
                    return ok
                # The follow-up command must not be eaten by the anti-feedback
                # gate. The gate is anchored to the moment playback was
                # actually cut — synthesis teardown can take hundreds of ms
                # and would otherwise mute the start of the command.
                if interrupted:
                    if ack_spoken:
                        self._gate_input(self._post_playback_gate_seconds())
                    else:
                        remaining = (
                            self._interrupted_at
                            + _BARGE_TAIL_GATE_SECONDS
                            - time.time()
                        )
                        if remaining > 0:
                            self._gate_input(remaining)
                else:
                    self._gate_input(self._post_playback_gate_seconds())
                self._publish_sent(channel, content, conversation_id)
                # _after_turn reads this to pick the short post-barge-in
                # listening timeout instead of follow_up_seconds; only the
                # voice thread's own replies feed a voice turn.
                if threading.current_thread() is self._thread:
                    self._turn_barged = interrupted
                # When send() runs on an external thread (notifications), the
                # voice loop is not there to pick the next state.
                if threading.current_thread() is not self._thread and (
                    self._state == VoiceState.SPEAKING
                ):
                    self._set_state(VoiceState.IDLE)
        return ok

    def status(self) -> ChannelStatus:
        """Return the current connection status."""
        return self._status

    def list_channels(self) -> List[str]:
        """Return available channel identifiers."""
        return ["voice"]

    def on_message(self, handler: ChannelHandler) -> None:
        """Register a callback for incoming messages."""
        self._handlers.append(handler)

    # -- voice-specific helpers -------------------------------------------------

    @property
    def voice_state(self) -> VoiceState:
        """The current state of the voice loop."""
        return self._state

    def mute(self) -> None:
        """Stop reacting to the wake word until :meth:`unmute`."""
        self._set_state(VoiceState.MUTED)

    def unmute(self) -> None:
        """Resume wake word detection."""
        if self._state == VoiceState.MUTED:
            self._set_state(VoiceState.IDLE)

    # -- dependency resolution ----------------------------------------------------

    def _get_config(self) -> Any:
        if self._config is None:
            from openjarvis.core.config import load_config

            self._config = load_config()
        return self._config

    def _get_capture(self) -> Any:
        if self._capture is None:
            from openjarvis.speech.capture import MicCapture

            cfg = self._voice_cfg
            self._capture = MicCapture(
                sample_rate=16000,
                device=cfg.input_device or None,
            )
        return self._capture

    def _get_wake(self) -> Any:
        if self._wake_backend is None:
            import openjarvis.speech  # noqa: F401 — trigger registration
            from openjarvis.core.registry import WakeWordRegistry

            cfg = self._voice_cfg
            backend_cls = WakeWordRegistry.get(cfg.wake_backend)
            self._wake_backend = backend_cls(
                model_path=cfg.wake_model_path,
                threshold=cfg.wake_threshold,
            )
        return self._wake_backend

    def _get_stt(self) -> Any:
        if self._stt_backend is None:
            with self._stt_lock:
                if self._stt_backend is None:
                    from openjarvis.speech._discovery import get_speech_backend

                    self._stt_backend = get_speech_backend(self._get_config())
        return self._stt_backend

    def _get_eot(self) -> Any:
        """Smart Turn end-of-turn detector, or None when disabled/unavailable."""
        if not self._voice_cfg.eot_enabled:
            return None
        if self._eot is None:
            from openjarvis.speech.turn_detector import SmartTurnDetector

            self._eot = SmartTurnDetector(model_path=self._voice_cfg.eot_model_path)
        return self._eot if self._eot.available else None

    def _get_tts(self) -> Any:
        if self._tts_backend is None:
            with self._tts_lock:
                if self._tts_backend is None:
                    from openjarvis.speech._tts_discovery import (
                        get_tts_backend,
                        voice_preferences,
                    )

                    preferred, _, _ = voice_preferences(self._get_config())
                    self._tts_backend = get_tts_backend(
                        preferred,
                        config=self._get_config(),
                        attempted=self._tts_attempted,
                    )
        return self._tts_backend

    def _start_warmup(self) -> None:
        """Preload the STT and TTS models in the background while idle.

        Both backends lazy-load on first use, which made the first exchange
        after startup sluggish: the wake word itself is fast, but the first
        transcription paid the faster-whisper model load and the first reply
        paid the torch import plus the TTS pipeline construction (several
        seconds each). Hydro spends most of its life waiting for the wake
        word, so warming the models during that idle window hides the cost —
        by the time a first command finishes, everything is hot.
        """

        def warm(name: str, resolve: Any) -> None:
            try:
                backend = resolve()
                if backend is not None and not backend.health():
                    logger.debug("%s warmup: backend reports unhealthy", name)
            except Exception:
                logger.debug(
                    "%s warmup failed (it will retry lazily on first use)",
                    name,
                    exc_info=True,
                )

        threading.Thread(
            target=warm,
            args=("STT", self._get_stt),
            name="voice-warmup-stt",
            daemon=True,
        ).start()
        threading.Thread(
            target=warm,
            args=("TTS", self._get_tts),
            name="voice-warmup-tts",
            daemon=True,
        ).start()

        def warm_eot() -> None:
            # The first turn otherwise pays the one-time model download
            # (~8.7 MB) plus ONNX graph initialization mid-conversation.
            try:
                detector = self._get_eot()
                if detector is not None:
                    detector.warmup()
            except Exception:
                logger.debug("EOT warmup failed", exc_info=True)

        if self._voice_cfg.eot_enabled:
            threading.Thread(
                target=warm_eot,
                name="voice-warmup-eot",
                daemon=True,
            ).start()
        if self._voice_cfg.llm_warm:
            threading.Thread(
                target=self._warm_llm_loop,
                name="voice-warmup-llm",
                daemon=True,
            ).start()

    def _warm_llm_loop(self) -> None:
        """Preload the chat LLM, then keep it resident for as long as we run.

        Ollama evicts idle models after 5 minutes by default: without the
        refresh, a voice turn after a quiet evening would pay the weight
        loading again. Re-warming at half the keep-alive interval costs one
        tiny empty HTTP request — no tokens are ever generated.
        """
        try:
            from openjarvis.engine.preload import (
                parse_keep_alive_seconds,
                warm_configured_llm,
            )

            keep_alive = self._voice_cfg.llm_keep_alive
            config = self._get_config()
            if warm_configured_llm(config, keep_alive) is None:
                return
            interval = parse_keep_alive_seconds(keep_alive)
            if interval is None:
                return  # negative keep_alive: Ollama never unloads
            refresh = max(interval / 2, 10.0)
            while not self._stop_event.wait(refresh):
                warm_configured_llm(config, keep_alive)
        except Exception:
            logger.debug("LLM warmup loop stopped", exc_info=True)

    # -- the always-on loop -------------------------------------------------------

    def _greeting_text(self) -> str:
        """Startup greeting: one complete variant picked at random."""
        return random.choice(_GREETING_PHRASES)

    def _greet(self) -> None:
        """Speak the startup greeting once, then return to idle.

        Runs on the first wake-word detection of the session (see
        ``_greeting_pending``): the same SPEAKING cycle as a reply — barge
        listener armed, mic gated on the tail — but skips the turn
        bookkeeping: there is no follow-up window and no "Yes, sir?" ack
        after an interrupt, the loop simply goes back to waiting for the
        wake word.
        """
        if self._speech_stop.is_set():
            return
        try:
            self._set_state(VoiceState.SPEAKING)
            self._speak_abort.clear()
            self._start_barge_listener()
            self._speak(self._greeting_text())
            self._wait_speech_idle()
        except Exception:
            logger.debug("Startup greeting failed", exc_info=True)
        finally:
            interrupted = self._speak_abort.is_set()
            self._stop_barge_listener()
            self._speak_abort.clear()
            if interrupted and self._exit_during_playback:
                self._exit_during_playback = False
                self._handle_exit_command()
                return
            if interrupted:
                remaining = (
                    self._interrupted_at + _BARGE_TAIL_GATE_SECONDS - time.time()
                )
                if remaining > 0:
                    self._gate_input(remaining)
            else:
                self._gate_input(self._post_playback_gate_seconds())
            self._turn_barged = False
            self._set_state(VoiceState.IDLE)

    def _run(self) -> None:
        capture = None
        try:
            capture = self._get_capture()
            capture.start()
            # Surface wake model errors at startup rather than per frame.
            wake = self._get_wake()
            if not wake.health():
                detail = getattr(wake, "_last_error", None) or "wake backend unhealthy"
                raise RuntimeError(str(detail))
            self._status = ChannelStatus.CONNECTED
        except Exception as exc:
            self._start_error = str(exc)
            self._state = VoiceState.ERROR
            logger.error("Voice channel startup failed: %s", exc)
            self._started_event.set()
            if capture is not None:
                capture.stop()
            return
        self._started_event.set()
        self._start_warmup()
        logger.info(
            "Voice channel listening for the wake word (%s)",
            self._voice_cfg.assistant_name,
        )
        try:
            while not self._stop_event.is_set():
                if (
                    self._state == VoiceState.SPEAKING
                    and self._barge_thread is not None
                    and self._barge_thread.is_alive()
                ):
                    # The barge-in listener owns the microphone while we
                    # speak; frames it does not use would be gated anyway.
                    self._stop_event.wait(0.05)
                    continue
                try:
                    pcm, captured_at = capture.read(timeout=0.5)
                except queue.Empty:
                    self._input_level = 0.0
                    continue
                rms = self._meter_input(pcm)
                if captured_at < self._input_gate_until:
                    continue
                if self._state == VoiceState.IDLE:
                    self._feed_idle(pcm, rms)
                elif self._state == VoiceState.LISTENING:
                    self._feed_listening(pcm, rms)
        except Exception:
            logger.exception("Voice loop crashed")
            self._state = VoiceState.ERROR
            self._status = ChannelStatus.ERROR
        finally:
            capture.stop()

    def _feed_idle(self, pcm: bytes, rms: Optional[float] = None) -> None:
        self._preroll.append(pcm)
        if self._session_active and self._voice_cfg.always_listening:
            self._feed_idle_speech(pcm, rms)
            return
        wake = self._get_wake()
        try:
            with self._wake_lock:
                detection = wake.process(pcm)
        except Exception as exc:
            logger.error("Wake word backend error: %s", exc)
            self._state = VoiceState.ERROR
            self._status = ChannelStatus.ERROR
            return
        if detection is None:
            return
        logger.info(
            "Wake word detected: %s (score %.2f)", detection.model, detection.score
        )
        with self._wake_lock:
            wake.reset()
        if self._greeting_pending:
            # First wake of the session: answer "Hydro" with the greeting,
            # then start listening for the actual command.
            self._greeting_pending = False
            self._greet()
        self._begin_listening(follow_up=False)
        if self._voice_cfg.acknowledgement_beep:
            self._beep()
            self._gate_input(0.25)

    def _feed_idle_speech(self, pcm: bytes, rms: Optional[float] = None) -> None:
        """Always-listening idle: sustained speech starts a turn directly.

        Runs instead of the wake-word detector once ``_session_active`` —
        the wake word is only needed to activate the session. The confirm
        window rejects clicks and bumps; the preroll already holds the
        speech onset for the utterance.
        """
        threshold = (
            self._voice_cfg.idle_speech_threshold or self._voice_cfg.silence_threshold
        )
        if (self._meter_input(pcm) if rms is None else rms) > threshold:
            self._idle_speech_frames += 1
            if (
                self._idle_speech_frames * self._frame_seconds
                >= _IDLE_SPEECH_CONFIRM_SECONDS
            ):
                self._idle_speech_frames = 0
                self._begin_listening(follow_up=False)
                # The confirming frames already count as speech — without
                # this the no-speech startup timeout could discard a fast
                # command before its first post-trigger frame arrives.
                self._speech_started = True
        else:
            self._idle_speech_frames = 0

    def _feed_listening(self, pcm: bytes, rms: Optional[float] = None) -> None:
        self._utterance.append(pcm)
        level = self._meter_input(pcm) if rms is None else rms
        if level > self._voice_cfg.silence_threshold:
            self._speech_started = True
            self._silence_frames = 0
            # Speech resumed: the next pause deserves a fresh evaluation —
            # otherwise a leftover re-evaluation timestamp from the previous
            # pause would defer it arbitrarily.
            self._eot_next_eval = 0.0
            self._eot_complete_pending = False
        elif level < self._voice_cfg.silence_threshold * 0.6:
            self._silence_frames += 1
        # Hysteresis band (0.6x–1x the threshold): trailing syllables and
        # unvoiced consonants dip into it while the speaker is still talking.
        # Marginal frames neither reset nor grow the silence counter, so the
        # measured pause tracks the perceptual one instead of starting early.

        elapsed = time.monotonic() - self._utterance_started_at
        if not self._speech_started:
            if self._follow_up_barged and self._voice_cfg.barge_in_timeout_seconds > 0:
                # After "Yes, sir?" the answer is expected right away.
                timeout = self._voice_cfg.barge_in_timeout_seconds
            elif self._follow_up:
                timeout = self._voice_cfg.follow_up_seconds
            else:
                timeout = self._voice_cfg.startup_timeout_seconds
            if elapsed >= timeout:
                logger.debug("No speech after wake word — back to idle")
                self._utterance = []
                self._enter_idle()
            return

        silence_elapsed = self._silence_frames * self._frame_seconds
        done = elapsed >= self._voice_cfg.max_utterance_seconds
        if not done:
            done = self._end_of_turn_reached(silence_elapsed)
        if done:
            frames = self._utterance
            self._utterance = []
            self._handle_utterance(frames)

    def _end_of_turn_reached(self, silence_elapsed: float) -> bool:
        """Decide whether the trailing pause ends the turn.

        With the Smart Turn detector the first pause past
        ``eot_trigger_seconds`` is judged semantically on the trailing 8 s
        of audio: an "incomplete" verdict keeps listening (re-evaluated as
        the pause grows) until ``eot_max_seconds`` caps the wait. A single
        "complete" verdict never suffices — speakers pause after clauses
        that merely *sound* finished, and the model cannot read intent — so
        the verdict must persist across one re-evaluation before the turn
        commits. When the detector is disabled, unavailable, or inference
        breaks mid-turn, the historical fixed ``silence_seconds`` budget
        applies instead.
        """
        cfg = self._voice_cfg
        detector = self._get_eot()
        if detector is None or not self._speech_started or self._eot_broken_turn:
            return silence_elapsed >= cfg.silence_seconds
        if cfg.eot_mode == "hold":
            return self._eot_hold_decision(silence_elapsed, cfg, detector)
        if silence_elapsed < cfg.eot_trigger_seconds:
            return False
        if silence_elapsed >= cfg.eot_max_seconds:
            return True
        if silence_elapsed < self._eot_next_eval:
            return False
        prob = detector.predict(list(self._utterance))
        if prob < 0:
            # Inference failure — degrade this turn to the fixed budget.
            self._eot_broken_turn = True
            return silence_elapsed >= cfg.silence_seconds
        logger.debug(
            "End-of-turn probability %.3f after %.2fs pause", prob, silence_elapsed
        )
        self._eot_next_eval = silence_elapsed + cfg.eot_reeval_seconds
        if prob >= cfg.eot_threshold:
            if self._eot_complete_pending:
                return True  # second consecutive "complete" — commit
            self._eot_complete_pending = True
        else:
            self._eot_complete_pending = False
        return False

    def _eot_hold_decision(self, silence_elapsed, cfg, detector) -> bool:
        """Hold-only endpointing: the model can delay a commit, never cause one.

        The fixed ``silence_seconds`` budget decides when a pause becomes a
        commit candidate, exactly like the historical RMS endpointing — the
        worst case is therefore never worse than the legacy behavior. Only a
        pause the model judges *incomplete* is held open, re-evaluated as it
        grows, until ``eot_max_seconds`` caps the wait. "Complete" verdicts
        are not actionable: speakers pause after clauses that merely sound
        finished and continue with a conjunction, which audio-only models
        cannot predict — so trusting them cuts speakers mid-sentence.
        """
        if silence_elapsed < cfg.silence_seconds:
            return False
        if silence_elapsed >= cfg.eot_max_seconds:
            return True
        if silence_elapsed < self._eot_next_eval:
            return False
        prob = detector.predict(list(self._utterance))
        if prob < 0:
            # Inference failure with the budget already elapsed — commit.
            self._eot_broken_turn = True
            return True
        logger.debug(
            "End-of-turn hold probability %.3f after %.2fs pause", prob, silence_elapsed
        )
        self._eot_next_eval = silence_elapsed + cfg.eot_reeval_seconds
        return prob >= cfg.eot_threshold

    def _begin_listening(self, *, follow_up: bool, barged: bool = False) -> None:
        self._last_user_text = ""
        self._last_assistant_text = ""
        self._session_active = True
        self._idle_speech_frames = 0
        self._utterance = [] if follow_up else list(self._preroll)
        self._preroll.clear()
        self._utterance_started_at = time.monotonic()
        self._speech_started = False
        self._silence_frames = 0
        self._eot_next_eval = 0.0
        self._eot_broken_turn = False
        self._eot_complete_pending = False
        self._follow_up = follow_up
        self._follow_up_barged = barged
        self._set_state(VoiceState.LISTENING)

    def _enter_idle(self) -> None:
        try:
            with self._wake_lock:
                self._get_wake().reset()
        except Exception:
            logger.debug("Wake reset failed", exc_info=True)
        self._follow_up = False
        self._follow_up_barged = False
        self._idle_speech_frames = 0
        self._set_state(VoiceState.IDLE)

    def _handle_utterance(self, frames: List[bytes]) -> None:
        self._set_state(VoiceState.PROCESSING)
        try:
            text = self._transcribe(frames)
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            self._enter_idle()
            return
        # A phantom turn opened by the echo tail of the assistant's own
        # reply carries no user intent: dropping it here keeps Hydro from
        # answering (or shutting down on) its own voice — same outcome as
        # silence in the room.
        if self._is_echo_utterance(text):
            logger.info("Echo of own speech ignored (%r)", text)
            self._record_transcript("ignored", text)
            self._enter_idle()
            return
        # The exit phrase is matched on the raw transcript — before the
        # wake word is stripped — so "hydro out" still fires when the
        # assistant's name is part of the trigger. It must not fire when
        # the phrase is only the speaker bleed of the assistant reading
        # those very words aloud.
        exiting = self._exit_phrase_matched(text)
        if exiting and not self._echo_suppressed(exiting):
            self._record_transcript("user", text)
            self._handle_exit_command()
            return
        if exiting:
            logger.info("Exit phrase echo suppressed (%r)", text)
        if self._voice_cfg.strip_wake_word:
            text = self._strip_wake_word(text)
        if not text:
            logger.debug("Nothing transcribed — ignoring")
            self._enter_idle()
            return

        self._last_user_text = text
        self._record_transcript("user", text)
        logger.info("Voice input: %s", text)
        message = ChannelMessage(
            channel="voice",
            sender="voice-user",
            content=text,
            message_id=uuid.uuid4().hex,
            conversation_id="voice",
            metadata={"wake_backend": self._voice_cfg.wake_backend},
        )
        self.sentence_callback = self._speak_stream_sentence
        with self._filler_lock:
            self._filler_spoken = False
        self._tasks.begin(text)
        try:
            for handler in self._handlers:
                try:
                    handler(message)
                except Exception:
                    logger.exception("Voice message handler error")
        finally:
            self.sentence_callback = None
            self._tasks.end()
        self._after_turn()

    def _after_turn(self) -> None:
        self._cancel_tool_fillers()
        if self._stop_event.is_set():
            return
        barged = self._turn_barged
        self._turn_barged = False
        if self._voice_cfg.follow_up_seconds > 0:
            self._begin_listening(follow_up=True, barged=barged)
        else:
            self._enter_idle()

    # -- dead-air fillers while tools run --------------------------------------

    def _tool_filler_text(self) -> str:
        """Filler beat: configured phrase(s), else a random built-in.

        Same knob pattern as ``exit_reply``: empty/unset draws from
        ``_TOOL_FILLER_PHRASES``; a string is spoken verbatim; a non-empty
        list picks randomly; an empty list silences fillers.
        """
        raw = getattr(self._voice_cfg, "tool_fillers", "")
        if isinstance(raw, (list, tuple)):
            phrases = [str(p).strip() for p in raw if str(p).strip()]
            return random.choice(phrases) if phrases else ""
        text = str(raw or "").strip()
        return text or random.choice(_TOOL_FILLER_PHRASES)

    def _cancel_tool_fillers(self) -> None:
        """Drop every pending filler timer (turn end, shutdown)."""
        with self._filler_lock:
            for timer in self._filler_timers:
                timer.cancel()
            self._filler_timers.clear()
            self._filler_running = 0

    def _on_tool_fill_start(self, event: Any) -> None:
        """Arm the dead-air timer for a tool call, when fillers apply."""
        tool = str(event.data.get("tool") or "")
        if not tool or tool in _FILLER_SKIP_TOOLS:
            return
        seconds = float(getattr(self._voice_cfg, "tool_filler_seconds", 0) or 0)
        if seconds <= 0 or self._stop_event.is_set():
            return
        if self._state not in (VoiceState.PROCESSING, VoiceState.SPEAKING):
            # Background managed-agent ticks publish the same events; only
            # a voice turn can have dead air worth filling. SPEAKING counts:
            # the state flips when the model narrates before the call, and
            # the tool's silence that follows is exactly the gap to fill.
            return
        with self._filler_lock:
            self._filler_running += 1
            timer = threading.Timer(seconds, self._fire_tool_filler)
            timer.daemon = True
            self._filler_timers.append(timer)
            timer.start()

    def _on_tool_fill_end(self, event: Any) -> None:
        """Tool finished — cancel fillers once no parallel call remains."""
        tool = str(event.data.get("tool") or "")
        if not tool or tool in _FILLER_SKIP_TOOLS:
            return
        with self._filler_lock:
            if self._filler_running == 0:
                # END whose START was never counted (e.g. a background
                # agent's call published while no voice turn was active)
                # must not cancel a legitimately armed filler.
                return
            self._filler_running -= 1
            if self._filler_running > 0:
                return
            for timer in self._filler_timers:
                timer.cancel()
            self._filler_timers.clear()

    def _fire_tool_filler(self) -> None:
        """Speak one filler beat if the turn is still genuinely silent.

        Runs on the timer thread long after arming, so every condition is
        re-checked here: the turn must still be processing (not answered,
        not ended), nothing may be playing or queued, no filler may have
        fired this turn yet, and speech that ended moments ago — a "let
        me check" the model streamed itself — already covers the gap.
        """
        try:
            if self._stop_event.is_set() or self._speech_stop.is_set():
                return
            if self._state not in (VoiceState.PROCESSING, VoiceState.SPEAKING):
                return
            if isinstance(self._voice_cfg.tool_fillers, (list, tuple)) and not [
                p for p in self._voice_cfg.tool_fillers if str(p).strip()
            ]:
                return  # explicit empty array: fillers silenced
            with self._speech_cond:
                if self._speech_inflight > 0:
                    return
            with self._spoken_lock:
                now_playing = self._spoken_now is not None
                recent_end = self._spoken_recent[-1][1] if self._spoken_recent else 0.0
            if now_playing or time.time() - recent_end < 2.5:
                return
            text = self._tool_filler_text()
            if not text:
                return
            with self._filler_lock:
                if self._filler_spoken:
                    return
                self._filler_spoken = True
            logger.info("Dead air during tool call — speaking filler %r", text)
            self._enqueue_speech(text, trail_pause=True)
        except Exception:
            logger.debug("Tool filler failed", exc_info=True)

    def _farewell_text(self) -> str:
        """Exit reply: configured phrase(s), else a random built-in farewell.

        ``exit_reply`` empty/unset draws from ``_FAREWELL_PHRASES``; a
        string is spoken verbatim; a non-empty list picks randomly; an
        empty list means exit silently.
        """
        raw = getattr(self._voice_cfg, "exit_reply", "")
        if isinstance(raw, (list, tuple)):
            phrases = [str(p).strip() for p in raw if str(p).strip()]
            return random.choice(phrases) if phrases else ""
        text = str(raw or "").strip()
        return text or random.choice(_FAREWELL_PHRASES)

    def _handle_exit_command(self) -> None:
        """Exit phrase heard: say goodbye, then shut the channel down."""
        logger.info("Exit phrase heard — shutting the voice channel down")
        reply = self._farewell_text()
        if reply and not self._stop_event.is_set():
            # SPEAKING without a barge listener: the reply is the last thing
            # played, so there is nothing left to interrupt.
            self._set_state(VoiceState.SPEAKING)
            self._speak_abort.clear()
            try:
                self._speak(reply)
                self._wait_speech_idle()
            except Exception:
                logger.debug("Exit reply failed", exc_info=True)
            finally:
                self._speak_abort.clear()
                self._set_state(VoiceState.IDLE)
        self._request_exit()

    def _request_exit(self) -> None:
        """Signal shutdown: stop the voice loop and notify the owner."""
        self.exit_requested.set()
        self._stop_event.set()
        self._speech_stop.set()
        self._speak_abort.set()
        callback = self.on_exit
        if callback is not None:
            try:
                callback()
            except Exception:
                logger.exception("Voice exit callback failed")

    def request_exit(self) -> None:
        """Public shutdown request (the overlay UI server exposes it)."""
        self._request_exit()

    # -- barge-in (interrupting playback with the wake word) ----------------------

    def _start_barge_listener(self) -> None:
        """Spawn the monitor that lets the user cut speech short."""
        if not self._voice_cfg.barge_in:
            return
        if self._barge_thread is not None and self._barge_thread.is_alive():
            return
        capture = self._capture
        if capture is None:
            return
        if self._barge_phrases():
            # Keyword mode transcribes playback audio — it needs the STT
            # backend, not the wake-word model.
            if self._get_stt() is None:
                return
        elif self._wake_backend is None:
            return
        self._barge_started_at = time.time()
        self._barge_stop.clear()
        self._barge_thread = threading.Thread(
            target=self._barge_listen, name="voice-barge-in", daemon=True
        )
        self._barge_thread.start()

    def _stop_barge_listener(self) -> None:
        """Stop the monitor and wait for it to release the microphone."""
        self._barge_stop.set()
        thread = self._barge_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self._barge_thread = None

    @staticmethod
    def _phrase_list(raw: Any) -> list[str]:
        """Normalize a phrase knob (string or list) into non-blank strings."""
        raw = raw or ""
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        return [p for p in (str(item).strip() for item in items) if p]

    def _barge_phrases(self) -> list[str]:
        """Barge-in trigger phrases — ``barge_in_phrase`` accepts a single
        string or a list of strings; blanks are dropped."""
        return self._phrase_list(self._voice_cfg.barge_in_phrase)

    def _exit_phrases(self) -> list[str]:
        """Shutdown trigger phrases — ``exit_phrase`` takes the same
        string-or-list form as ``barge_in_phrase``."""
        return self._phrase_list(getattr(self._voice_cfg, "exit_phrase", ""))

    def _barge_ack_text(self) -> str:
        """Barge-in acknowledgement: configured phrase(s), else a random
        built-in "yes, sir"-style reply.

        ``barge_in_ack`` empty/unset draws from ``_BARGE_ACK_PHRASES``; a
        string is spoken verbatim; a non-empty list picks randomly; an
        empty list means no acknowledgement.
        """
        raw = getattr(self._voice_cfg, "barge_in_ack", "")
        if isinstance(raw, (list, tuple)):
            phrases = [str(p).strip() for p in raw if str(p).strip()]
            return random.choice(phrases) if phrases else ""
        text = str(raw or "").strip()
        return text or random.choice(_BARGE_ACK_PHRASES)

    def _barge_listen(self) -> None:
        if self._barge_phrases():
            self._barge_listen_phrase()
        else:
            self._barge_listen_wake()

    def _barge_listen_wake(self) -> None:
        """Feed live mic frames to the wake detector until speech ends.

        Runs only while :attr:`VoiceState.SPEAKING`. Frames already queued
        when playback started (captured before ``_barge_started_at``, e.g.
        the user talking while the agent was still thinking) are drained
        without being scored, so stale audio cannot fake an interruption.
        """
        capture = self._capture
        wake = self._wake_backend
        started_at = self._barge_started_at
        try:
            while not self._barge_stop.is_set() and self._state == VoiceState.SPEAKING:
                try:
                    pcm, captured_at = capture.read(timeout=0.1)
                except queue.Empty:
                    continue
                self._meter_input(pcm)
                if captured_at < started_at:
                    continue
                with self._wake_lock:
                    detection = wake.process(pcm)
                    if detection is not None:
                        wake.reset()
                if detection is None:
                    continue
                logger.info(
                    "Barge-in: wake word during playback (score %.2f)",
                    detection.score,
                )
                self._request_interrupt()
                return
        except Exception:
            logger.debug("Barge-in listener stopped", exc_info=True)

    def _barge_listen_phrase(self) -> None:
        """Transcribe playback-period audio and cut the reply on the phrase.

        The wake-word model cannot serve when the barge-in phrase differs
        from the assistant's name: the TTS voice saying the name is exactly
        what used to self-interrupt replies. STT keyword spotting accepts
        any phrase at the cost of periodic transcriptions — kept cheap by
        only checking at the fast interval where speech could be (recent
        burst activity or a just-ended burst) and dropping to a slow
        safety-net cadence on pure TTS bleed.
        """
        from openjarvis.speech.capture import frames_to_wav

        capture = self._capture
        stt = self._get_stt()
        if capture is None or stt is None:
            return
        started_at = self._barge_started_at
        speech_cfg = self._get_config().speech
        language = (getattr(speech_cfg, "language", "") or "").strip() or None
        window_bytes = int(_BARGE_STT_WINDOW_SECONDS * 16000 * 2)
        min_bytes = int(_BARGE_STT_MIN_SECONDS * 16000 * 2)
        buf = bytearray()
        # First periodic check one interval after playback start — with
        # last_check=0 the ~1 s minimum buffer would fire it immediately,
        # making the interval meaningless for the first check.
        last_check = started_at
        burst_pending = False
        gate = _BargeBurstGate()
        try:
            while not self._barge_stop.is_set() and self._state == VoiceState.SPEAKING:
                try:
                    pcm, captured_at = capture.read(timeout=0.1)
                except queue.Empty:
                    continue
                self._meter_input(pcm)
                if captured_at < started_at:
                    continue
                buf += pcm
                if len(buf) > window_bytes:
                    del buf[:-window_bytes]
                # The gate runs on capture timestamps so queued frames
                # drained after a slow STT call keep their real spacing.
                if gate.feed(pcm, captured_at):
                    burst_pending = True
                now = time.time()
                if len(buf) < min_bytes:
                    continue
                # Periodic checks only make sense where someone could be
                # talking: during the baseline seed (bleed level unknown)
                # or within _BARGE_ACTIVITY_SECONDS of the last loud
                # frame they run at the fast interval; pure TTS bleed
                # drops to the slow safety-net cadence so Parakeet is not
                # re-transcribing Hydro's own voice every second.
                recent_speech = (
                    not gate.seeded
                    or gate.seconds_since_loud(now) < _BARGE_ACTIVITY_SECONDS
                )
                if burst_pending:
                    pass  # a burst just ended — check immediately
                elif not recent_speech:
                    if now - last_check < _BARGE_STT_IDLE_INTERVAL_SECONDS:
                        continue
                elif now - last_check < _BARGE_STT_INTERVAL_SECONDS:
                    continue
                burst_pending = False
                last_check = now
                window = bytes(buf)
                if not _pcm_has_level(window, _BARGE_STT_MIN_LEVEL):
                    continue
                try:
                    wav = frames_to_wav([window], sample_rate=16000)
                    result = stt.transcribe(wav, format="wav", language=language)
                    text = getattr(result, "text", "") or ""
                except Exception:
                    logger.debug("Barge-in STT check failed", exc_info=True)
                    continue
                text = text.strip()
                # Non-empty transcripts are logged even without a hit: they
                # are mostly TTS bleed, and a configured phrase only fires
                # when Parakeet happens to emit it contiguously — seeing
                # what it heard is the only way to tune the trigger list.
                # Empty results carry no signal, so they are not logged.
                if text:
                    logger.debug("Barge-in STT heard: %r", text)
                barged = self._barge_phrase_matched(text)
                if barged:
                    # TTS bleed transcribes back into exact phrases when
                    # the reply itself mentions them — only fire when the
                    # phrase is not part of what is being spoken right now.
                    if self._echo_suppressed(barged):
                        logger.info(
                            "Barge-in: echo trigger suppressed (%r)", text
                        )
                    else:
                        logger.info(
                            "Barge-in: phrase heard during playback (%r)", text
                        )
                        self._request_interrupt()
                        return
                # The exit command works mid-reply too: cut playback and
                # let the reply's finally route to shutdown. Only the STT
                # phrase mode can hear it — the wake-word listener scores
                # single-word detections and cannot match a phrase.
                exiting = self._exit_phrase_matched(text)
                if exiting:
                    if self._echo_suppressed(exiting):
                        logger.info(
                            "Exit phrase echo suppressed during playback (%r)",
                            text,
                        )
                    else:
                        logger.info(
                            "Exit phrase heard during playback (%r)", text
                        )
                        self._exit_during_playback = True
                        self._request_interrupt()
                        return
        except Exception:
            logger.debug("Barge-in listener stopped", exc_info=True)

    @staticmethod
    def _match_normalize(value: str) -> str:
        value = re.sub(r"[^a-z0-9\s]", " ", value.lower())
        value = re.sub(r"\s+", " ", value)
        return re.sub(r"\bokay\b", "ok", value)

    def _phrases_matched(self, text: str, phrases: List[str]) -> Optional[str]:
        """The first configured phrase ``text`` contains as whole words.

        Normalization lowercases, strips punctuation and maps the common
        Whisper spelling "okay" onto "ok", so "OK, stop." and "okay stop"
        both match a configured "ok stop". The space-padded substring check
        keeps matches contiguous and word-boundaried ("book report" cannot
        fire "ok stop", "attend" cannot fire "attends").
        """
        if not text or not phrases:
            return None
        haystack = f" {self._match_normalize(text)} "
        for phrase in phrases:
            needle = self._match_normalize(phrase).strip()
            if needle and f" {needle} " in haystack:
                return phrase
        return None

    def _phrases_match(self, text: str, phrases: List[str]) -> bool:
        """True when ``text`` contains any phrase as whole words."""
        return self._phrases_matched(text, phrases) is not None

    # -- self-echo suppression ---------------------------------------------------

    def _record_spoken_start(self, text: str) -> None:
        """Mark *text* as hitting the speakers right now.

        The echo matters from the item's first syllable — recording only
        at playback end would leave the memory empty exactly while the
        barge-in listener transcribes the bleed. Aborted items still land
        in the recency window when playback stops: a slight
        over-approximation that can only suppress a trigger the assistant
        nearly said, never the reverse.
        """
        normalized = self._match_normalize(text).strip()
        with self._spoken_lock:
            self._spoken_now = normalized or None

    def _record_spoken_end(self, text: str) -> None:
        """Move the playing text into the recency window, anchored at end."""
        normalized = self._match_normalize(text).strip()
        with self._spoken_lock:
            if normalized:
                self._spoken_recent.append((normalized, time.time()))
            self._spoken_now = None

    def _echo_memory_seconds(self) -> float:
        value = getattr(self._voice_cfg, "echo_memory_seconds", 6.0)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 6.0

    def _live_spoken(self) -> List[str]:
        """Normalized spoken items still inside the echo memory window."""
        now = time.time()
        window = self._echo_memory_seconds()
        with self._spoken_lock:
            while self._spoken_recent and (
                now - self._spoken_recent[0][1] > window
            ):
                self._spoken_recent.popleft()
            live = [spoken for spoken, _ in self._spoken_recent]
            if self._spoken_now:
                live.insert(0, self._spoken_now)
            return live

    def _echo_suppression_on(self) -> bool:
        return bool(getattr(self._voice_cfg, "self_echo_suppression", True))

    def _echo_suppressed(self, phrase: str) -> bool:
        """True when *phrase* appears in recently played speech — meaning a
        trigger match is the assistant hearing its own voice off the
        speakers (reading a doc, quoting the user, announcing verbatim),
        not the user commanding."""
        if not self._echo_suppression_on():
            return False
        needle = self._match_normalize(phrase).strip()
        if not needle:
            return False
        padded = f" {needle} "
        return any(
            padded in f" {spoken} " for spoken in self._live_spoken()
        )

    def _is_echo_utterance(self, text: str) -> bool:
        """True when the whole transcript is a contiguous span of recently
        played speech — a phantom turn opened by the echo tail of a reply
        rather than anything the user said.

        Contiguity (not word overlap) is what keeps this safe: dropping a
        real command requires the user to repeat an exact multi-word span
        of the assistant's last few seconds of speech within the memory
        window, which does not happen in practice. Below three words the
        judgement is too weak — "yes"/"no" answers are legitimate turns.
        """
        if not self._echo_suppression_on():
            return False
        normalized = self._match_normalize(text).strip()
        if len(normalized.split()) < 3:
            return False
        spoken = self._live_spoken()
        if not spoken:
            return False
        joined = f" {' '.join(spoken)} "
        return f" {normalized} " in joined

    def _barge_phrase_matched(self, text: str) -> Optional[str]:
        """The barge-in trigger phrase ``text`` contains, if any."""
        return self._phrases_matched(text, self._barge_phrases())

    def _exit_phrase_matched(self, text: str) -> Optional[str]:
        """The exit trigger phrase ``text`` contains, if any."""
        return self._phrases_matched(text, self._exit_phrases())

    def _barge_phrase_match(self, text: str) -> bool:
        """True when ``text`` contains any barge-in trigger phrase."""
        return self._phrases_match(text, self._barge_phrases())

    def _exit_phrase_match(self, text: str) -> bool:
        """True when ``text`` contains any exit trigger phrase."""
        return self._phrases_match(text, self._exit_phrases())

    def _request_interrupt(self) -> None:
        """Cut the current utterance as soon as possible.

        Sets the abort flag polled by the playback loops — the speech
        worker notices it at the next ~100 ms write slice and discards the
        PortAudio buffer on abort, and queued or in-flight synthesis is
        dropped by the epoch bump in ``_speech_reset``. The stream itself
        is only aborted by the thread that owns it: calling ``abort()``
        from this listener while another thread sits inside a blocking
        ``write()`` can hang or crash the process, so the flag alone
        carries the interrupt (~one slice of latency). ``_interrupted_at``
        anchors the post-playback input gate to the moment the audio
        actually stopped.
        """
        self._speak_abort.set()
        self._interrupted_at = time.time()
        self._speech_reset()

    def _speech_reset(self) -> None:
        """Invalidate queued and in-flight speech after a barge-in.

        Bumps the speech epoch so the producer and the worker drop the
        interrupted reply's remaining audio, zeroes the inflight count so
        ``_wait_speech_idle`` does not wait on stale synthesis, and
        releases the done events of items still sitting in either queue.
        The item the producer is currently filling is not in a queue — it
        resolves through the worker's stale check instead.
        """
        with self._speech_cond:
            self._speech_epoch += 1
            self._speech_inflight = 0
            self._speech_cond.notify_all()
        for q in (self._speech_items, self._speech_ready):
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, dict):
                    item["done"].set()

    # -- speech in/out ------------------------------------------------------------

    def _transcribe(self, frames: List[bytes]) -> str:
        from openjarvis.speech.capture import frames_to_wav

        stt = self._get_stt()
        if stt is None:
            raise RuntimeError(
                "No speech-to-text backend available — install the speech extras"
            )
        wav = frames_to_wav(frames, sample_rate=16000)
        speech_cfg = self._get_config().speech
        language = (getattr(speech_cfg, "language", "") or "").strip()
        hotwords = (getattr(speech_cfg, "hotwords", "") or "").strip()
        if getattr(stt, "supports_hotwords", False):
            agent_hotwords = getattr(self, "_managed_agent_hotwords", "")
            if agent_hotwords:
                terms = [term.strip() for term in hotwords.split(",") if term.strip()]
                seen = {term.casefold() for term in terms}
                terms.extend(
                    term for term in agent_hotwords.split(", ")
                    if term.casefold() not in seen
                )
                hotwords = ", ".join(terms)
        transcribe_kwargs: Dict[str, Any] = {
            "format": "wav",
            "language": language or None,
        }
        if hotwords:
            from inspect import signature

            if "hotwords" in signature(stt.transcribe).parameters:
                transcribe_kwargs["hotwords"] = hotwords
        result = stt.transcribe(wav, **transcribe_kwargs)
        return (result.text or "").strip()

    def _strip_wake_word(self, text: str) -> str:
        """Remove a leading wake word left over from the preroll audio.

        With a multi-word wake phrase ("wake up hydro") the 0.5 s preroll only
        captures its tail, so the transcript can start with the full phrase or
        any trailing fragment of it ("up hydro", "hydro") — strip all of them.
        """
        name = re.escape(self._voice_cfg.assistant_name.lower())
        prefix = r"(?:wake[\s-]*up|wake|up|hey|dis|ok)[\s,]+"
        pattern = rf"^\s*(?:{prefix})?{name}\b\s*[,.!?]?\s*"
        return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    # -- speech pipeline (producer threads feed a playback worker) ----------------

    def _speak(self, text: str, *, pitch_semitones: float = 0.0) -> None:
        """Speak *text* and wait until its playback has finished."""
        item = self._enqueue_speech(
            text, trail_pause=False, pitch_semitones=pitch_semitones
        )
        item["done"].wait()
        error = item.get("error")
        if error:
            raise RuntimeError(error)

    def _enqueue_speech(
        self,
        text: str,
        *,
        trail_pause: bool = False,
        pitch_semitones: float = 0.0,
    ) -> Dict[str, Any]:
        """Queue *text* for playback; returns the item tracking its done."""
        item = {
            "seq": self._speech_seq,
            "epoch": 0,
            "text": text,
            "trail_pause": trail_pause,
            "pitch_semitones": pitch_semitones,
            "done": threading.Event(),
            "error": None,
            "steps_q": queue.Queue(),
        }
        self._speech_seq += 1
        if self._speech_stop.is_set():
            # Channel is down: never leave a waiter hanging on a queue
            # nobody will drain.
            item["done"].set()
            item["error"] = "channel stopped"
            return item
        self._ensure_speech_threads()
        with self._speech_cond:
            # Epoch and inflight are claimed together so a concurrent
            # _speech_reset cannot strand the count.
            item["epoch"] = self._speech_epoch
            self._speech_inflight += 1
        self._speech_items.put(item)
        return item

    def _ensure_speech_threads(self) -> None:
        """Start the synthesis producer and playback worker (idempotent)."""
        if self._speech_stop.is_set():
            return
        with self._speech_thread_lock:
            if self._speech_stop.is_set():
                return
            if self._speech_producer is None or not self._speech_producer.is_alive():
                self._speech_producer = threading.Thread(
                    target=self._speech_producer_run,
                    name="voice-speech-producer",
                    daemon=True,
                )
                self._speech_producer.start()
            if self._speech_worker is None or not self._speech_worker.is_alive():
                self._speech_worker = threading.Thread(
                    target=self._speech_worker_run,
                    name="voice-speech",
                    daemon=True,
                )
                self._speech_worker.start()

    def _speech_get(self, q: "queue.Queue", block: bool) -> Optional[Dict[str, Any]]:
        """Next item from *q*; None on empty queue or shutdown."""
        while not self._speech_stop.is_set():
            try:
                if block:
                    return q.get(timeout=0.2)
                return q.get_nowait()
            except queue.Empty:
                if not block:
                    return None
        try:
            return q.get_nowait()
        except queue.Empty:
            return None

    def _speech_producer_run(self) -> None:
        """Synthesize queued items ahead of playback, strictly in order.

        Each item is handed to the playback worker as soon as it is picked
        up, then its step queue is filled — the worker starts on the first
        ready steps while synthesis continues behind it. One producer means
        the TTS backend never sees two generations at once, and after a
        barge-in the epoch check skips every stale item in microseconds
        instead of making the acknowledgement wait behind queued synthesis.
        """
        try:
            while not self._speech_stop.is_set():
                item = self._speech_get(self._speech_items, block=True)
                if item is None:
                    break
                self._speech_ready.put(item)
                self._fill_item_steps(item)
        except Exception:
            logger.exception("Speech producer crashed")
        finally:
            self._drain_speech_items(self._speech_items)

    def _fill_item_steps(self, item: Dict[str, Any]) -> None:
        """Push *item*'s audio steps into its queue; always ends with the
        sentinel so the consumer can never hang."""
        steps_q = item["steps_q"]
        try:
            for step in self._item_audio_steps(item):
                if self._speech_stop.is_set() or self._item_stale(item):
                    break
                steps_q.put(step)
        except Exception as exc:
            logger.exception("Speech synthesis failed for %r", item.get("text"))
            item["error"] = str(exc)
        finally:
            steps_q.put(_SPEECH_STEPS_END)

    def _speech_worker_run(self) -> None:
        """Play speech items in order as their steps are produced."""
        try:
            while not self._speech_stop.is_set():
                item = self._speech_get(self._speech_ready, block=True)
                if item is None:
                    break
                self._play_item(item)
        except Exception:
            logger.exception("Speech worker crashed")
        finally:
            self._drain_speech_items(self._speech_ready)
            self._speech_out.close()

    def _play_item(self, item: Dict[str, Any]) -> None:
        """Play one speech item from its producer-fed step queue."""
        error = None
        steps_q = item.get("steps_q")
        if steps_q is None:
            # Every enqueued item carries a queue; a hand-built one without
            # it resolves immediately rather than hanging the worker.
            self._resolve_item(item)
            return
        # Record what actually hits the speakers: the speakable transform,
        # not the raw item — markdown and code blocks never make a sound,
        # so they must not echo-suppress triggers either.
        spoken_text = speakable_text(str(item.get("text") or ""))
        if spoken_text:
            self._last_assistant_text = spoken_text
            # Items queued behind an interruption are drained, never heard.
            if not self._item_stale(item):
                self._record_transcript("assistant", spoken_text)
        self._record_spoken_start(spoken_text)
        try:
            while True:
                try:
                    step = steps_q.get(timeout=0.5)
                except queue.Empty:
                    # The producer may be mid-synthesis; re-check liveness
                    # so a stale or shutdown item never waits on it.
                    if self._speech_stop.is_set() or self._item_stale(item):
                        break
                    continue
                if step is _SPEECH_STEPS_END:
                    break
                if step[0] == "audio":
                    self._write_pcm(item, step[1], step[2])
                else:
                    self._output_level = 0.0
                    self._speech_out.silence(step[1], self._speak_abort)
                if self._speak_abort.is_set() or self._item_stale(item):
                    break
            if self._speak_abort.is_set():
                # Barge-in: discard the PortAudio buffer so the cut is
                # immediate instead of draining the queued tail.
                self._speech_out.abort()
        except Exception as exc:
            logger.exception("Speech playback failed")
            error = str(exc)
        finally:
            if error:
                item["error"] = error
            # The echo memory anchors its recency at playback end: whatever
            # the mic bleeds back is transcribed within the next few
            # seconds, so trigger matching can tell the assistant's own
            # voice apart.
            self._record_spoken_end(spoken_text)
            self._resolve_item(item)

    def _item_audio_steps(self, item: Dict[str, Any]):
        """Yield ``("audio", sample_rate, pcm)`` / ``("pause", seconds)``.

        Consumed by the item's producer thread, which queues the steps for
        the playback worker — audio is produced as fast as the TTS backend
        allows while the worker plays whatever is already queued, so
        first-audio latency is preserved and boundaries never stall. The
        abort flag, the speech epoch and the stop event are re-checked so
        an interrupted or superseded item stops producing audio promptly.
        """
        import numpy as np

        from openjarvis.speech._tts_discovery import (
            default_voice_for,
            voice_preferences,
        )
        from openjarvis.speech.voice_io import decode_wav, pitch_shift

        def stale() -> bool:
            return (
                self._speak_abort.is_set()
                or self._speech_stop.is_set()
                or item.get("epoch") != self._speech_epoch
            )

        tts = self._get_tts()
        if tts is None:
            raise RuntimeError(
                "No TTS backend available — install the voice extras (kokoro)"
            )
        config = self._get_config()
        want_backend, voice_id, speed = voice_preferences(config)
        active = getattr(tts, "backend_id", "") or ""
        if active != want_backend:
            voice_id = default_voice_for(active)
        synth_kwargs: Dict[str, Any] = {"output_format": "wav", "speed": speed}
        if voice_id:
            synth_kwargs["voice_id"] = voice_id

        stream_fn = getattr(tts, "synthesize_stream", None)
        raw_chunks = [c for c in split_for_speech(speakable_text(item["text"])) if c]
        # The TTS backend caps each call by tokens (upstream default ~50,
        # configurable via speech.tts_chunk_tokens ≈ 3.5 chars/token): an
        # unbreakable chunk over budget warns and can fail to reach EOS.
        speech_cfg = getattr(config, "speech", None)
        chunk_tokens = int(getattr(speech_cfg, "tts_chunk_tokens", 0) or 0)
        char_cap = int(chunk_tokens * 3.5) if chunk_tokens > 0 else 200
        groups = [_split_oversized(c, char_cap) for c in raw_chunks]
        chunks = [piece for group in groups for piece in group]
        # Flat index of each group's last piece — sentence pauses fire only
        # at original sentence boundaries, never mid-sentence.
        group_end = {
            sum(len(g) for g in groups[: i + 1]) - 1 for i in range(len(groups))
        }
        semitones = float(item.get("pitch_semitones") or 0.0)
        for index, chunk in enumerate(chunks):
            if stale():
                return
            if stream_fn is not None:
                stream_kwargs = {
                    key: value
                    for key, value in synth_kwargs.items()
                    if key in ("voice_id", "speed")
                }
                sample_rate, gen = stream_fn(chunk, **stream_kwargs)
                try:
                    if semitones:
                        # Pitch shifting needs the whole sentence chunk —
                        # buffer the stream, shift, then re-chunk for
                        # playback (same pattern as the WSOLA speed path).
                        parts = [
                            np.asarray(c, dtype=np.float32).reshape(-1) for c in gen
                        ]
                        audio = (
                            np.concatenate(parts)
                            if parts
                            else np.zeros(0, dtype=np.float32)
                        )
                        audio = pitch_shift(audio, semitones, sample_rate)
                        step = max(1, int(sample_rate * 0.1))
                        for offset in range(0, audio.size, step):
                            if stale():
                                break
                            yield (
                                "audio",
                                sample_rate,
                                audio[offset : offset + step],
                            )
                    else:
                        for pcm in gen:
                            if stale():
                                break
                            yield ("audio", sample_rate, pcm)
                finally:
                    close = getattr(gen, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass
            else:
                result = tts.synthesize(chunk, **synth_kwargs)
                if stale():
                    return
                sample_rate, data = decode_wav(result.audio, result.sample_rate)
                if semitones:
                    data = pitch_shift(data, semitones, sample_rate)
                yield ("audio", sample_rate, data)
            # Punctuation-aware breathing room between sentences — emitted
            # as a pause step so collected audio stays identical to live.
            # Only at original sentence boundaries: pieces of an oversized
            # chunk play back-to-back with no pause inserted mid-sentence.
            if index in group_end and index < len(chunks) - 1 and not stale():
                pause = self._sentence_pause_seconds(chunk)
                if pause > 0:
                    yield ("pause", pause)
        if item.get("trail_pause") and not stale():
            pause = self._sentence_pause_seconds(item["text"])
            if pause > 0:
                yield ("pause", pause)

    def _write_pcm(self, item: Dict[str, Any], sample_rate: int, pcm: Any) -> None:
        """Write one PCM array in ~100 ms slices for abort granularity."""
        import numpy as np

        data = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if data.size == 0:
            return
        step = max(1, int(sample_rate * _SPEECH_WRITE_SECONDS))
        for offset in range(0, data.size, step):
            if self._speak_abort.is_set() or self._item_stale(item):
                return
            chunk = data[offset : offset + step]
            self._output_level = min(
                1.0, float(np.sqrt(np.mean(chunk * chunk))) / _OUTPUT_LEVEL_FULL_SCALE
            )
            bands, self._output_tone = _tone_metrics(chunk, sample_rate)
            floor = min(1.0, self._output_level / 0.03)
            self._output_bands = [round(band * floor, 4) for band in bands]
            self._speech_out.write(
                chunk,
                sample_rate,
                self._speak_abort,
            )

    def _item_stale(self, item: Dict[str, Any]) -> bool:
        """True when *item* was superseded (barge-in) or shutdown began."""
        return self._speech_stop.is_set() or item.get("epoch") != self._speech_epoch

    def _resolve_item(self, item: Dict[str, Any]) -> None:
        """Mark *item* done and release send()/confirm() waiters."""
        item["done"].set()
        with self._speech_cond:
            if item.get("epoch") == self._speech_epoch:
                self._speech_inflight = max(0, self._speech_inflight - 1)
            self._speech_cond.notify_all()

    def _drain_speech_items(self, q: "queue.Queue") -> None:
        """Release every item still sitting in *q* (thread shutdown path)."""
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, dict):
                item["done"].set()
        with self._speech_cond:
            self._speech_inflight = 0
            self._speech_cond.notify_all()

    def _wait_speech_idle(self) -> None:
        """Block until every queued speech item has finished playing."""
        with self._speech_cond:
            while self._speech_inflight > 0 and not self._speech_stop.is_set():
                self._speech_cond.wait(timeout=0.5)

    def _post_playback_gate_seconds(self) -> float:
        """Anti-feedback gate duration after normal playback."""
        value = getattr(self._voice_cfg, "post_playback_gate_seconds", None)
        if value is None:
            return _POST_PLAYBACK_GATE_SECONDS
        return float(value)

    def _speak_stream_sentence(self, text: str) -> bool:
        """Queue one sentence of an LLM-streamed reply for playback.

        Invoked from ``system.ask(on_sentence=...)`` on the voice thread.
        The sentence is only enqueued — the speech worker synthesizes and
        plays it while the LLM keeps streaming the next ones, so generation
        runs ahead of playback instead of stalling at every boundary.
        Returns ``False`` when playback was interrupted so the caller can
        stop generating tokens nobody will hear (barge-in).
        """
        if self._speak_abort.is_set():
            return False
        if not (text or "").strip():
            return True
        if self._state != VoiceState.SPEAKING:
            # First streamed sentence: mirror what send() does for blocking
            # replies — SPEAKING state plus the barge-in listener.
            self._set_state(VoiceState.SPEAKING)
            self._speak_abort.clear()
            self._start_barge_listener()
        self._enqueue_speech(text, trail_pause=True)
        return not self._speak_abort.is_set()

    def _sentence_pause_seconds(self, chunk: str) -> float:
        """Trailing pause for a spoken chunk, scaled by terminal punctuation.

        ``sentence_pause_ms`` is the base for a plain period; "?" and "…"
        take twice it. 0 disables pauses entirely.
        """
        ms = float(getattr(self._voice_cfg, "sentence_pause_ms", 0) or 0)
        if ms <= 0:
            return 0.0
        if chunk.rstrip().endswith(("?", "…")):
            return ms * 2.0 / 1000.0
        return ms / 1000.0

    def _beep(self) -> None:
        """Short acknowledgement tone after a wake word detection."""
        try:
            import numpy as np
            import sounddevice as sd

            sample_rate = 16000
            duration = 0.12
            t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
            tone = (0.2 * np.sin(2 * np.pi * 880 * t)).astype("float32")
            sd.play(tone, sample_rate, device=self._voice_cfg.output_device or None)
            sd.wait()
        except Exception:
            logger.debug("Acknowledgement beep failed", exc_info=True)

    # -- internal helpers -----------------------------------------------------------

    def _gate_input(self, seconds: float) -> None:
        """Ignore audio captured before now + *seconds* (anti-feedback)."""
        self._input_gate_until = max(self._input_gate_until, time.time() + seconds)

    # -- tool confirmation (spoken yes/no) ----------------------------------------

    def _confirm_tool_call(self, prompt: str) -> bool:
        """Ask the user aloud whether a gated tool may run. Fail-closed.

        Called synchronously from ``ToolExecutor.execute`` on the voice
        thread: the main loop is blocked inside ``_handle_utterance``, so
        the microphone queue is exclusively ours. The prompt is spoken,
        the acoustic tail is gated, then a short utterance is captured and
        transcribed. Only an explicit yes approves; silence, timeout,
        ambiguous or off-topic answers refuse.
        """
        self._tasks.confirmation_started(prompt)
        approved = False
        try:
            approved = self._ask_confirmation(prompt)
        finally:
            self._tasks.confirmation_ended(approved)
        return approved

    def _ask_confirmation(self, prompt: str) -> bool:
        try:
            with self._confirm_lock:
                # A stale abort flag (e.g. an earlier barge-in this turn)
                # must not cut the question itself.
                self._speak_abort.clear()
                # The prompt goes through the speech queue like any reply —
                # it plays after whatever sentences are still pending, then
                # its done event releases us for the yes/no capture.
                item = self._enqueue_speech(prompt, trail_pause=False)
                item["done"].wait()
                if item.get("error"):
                    logger.debug("Confirmation prompt failed: %s", item["error"])
                    return False
                self._gate_input(self._post_playback_gate_seconds())
                answer = self._listen_confirmation()
            logger.info("Tool confirmation answer: %r", answer or "<none>")
            if not answer:
                return False
            if _CONFIRM_NO.search(answer):
                return False
            return bool(_CONFIRM_YES.search(answer))
        except Exception:
            logger.exception("Voice tool confirmation failed")
            return False

    def _listen_confirmation(self) -> str:
        """Capture one short utterance for a yes/no answer. "" -> silence."""
        from openjarvis.speech.capture import pcm_rms

        capture = self._get_capture()
        cfg = self._voice_cfg
        started_at = time.monotonic()
        deadline = started_at + cfg.confirm_timeout_seconds
        frames: List[bytes] = []
        speech_started = False
        silence_frames = 0
        while time.monotonic() < deadline:
            try:
                pcm, captured_at = capture.read(timeout=0.5)
            except queue.Empty:
                continue
            if captured_at < self._input_gate_until:
                continue
            frames.append(pcm)
            if pcm_rms(pcm) > cfg.silence_threshold:
                speech_started = True
                silence_frames = 0
            else:
                silence_frames += 1
            if not speech_started:
                continue
            elapsed = time.monotonic() - started_at
            if (
                silence_frames * self._frame_seconds >= cfg.silence_seconds
                or elapsed >= cfg.max_utterance_seconds
            ):
                break
        if not frames or not speech_started:
            return ""
        try:
            text = self._transcribe(frames)
        except Exception:
            logger.exception("Confirmation transcription failed")
            return ""
        self._record_transcript("user", text)
        return text

    def _set_state(self, state: VoiceState) -> None:
        # Compare by value (==), not identity: tool_resolver reloads
        # openjarvis.channels.* modules to repopulate registries, which can
        # leave callers holding enum members of a previous class object.
        if self._state == state:
            return
        logger.debug("Voice state: %s -> %s", self._state.value, state.value)
        leaving_speaking = (
            self._state == VoiceState.SPEAKING and state != VoiceState.SPEAKING
        )
        self._state = state
        if leaving_speaking:
            self._output_level = 0.0
            # Reply finished (or was cut): stop the stream but keep it
            # negotiated — the next reply restarts it in ~0 ms instead of
            # paying a fresh PortAudio open + priming silence every turn.
            self._speech_out.stop()

    def _publish_sent(self, channel: str, content: str, conversation_id: str) -> None:
        """Publish a CHANNEL_MESSAGE_SENT event on the bus."""
        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_SENT,
                {
                    "channel": channel,
                    "content": content,
                    "conversation_id": conversation_id,
                },
            )


__all__ = ["VoiceChannel", "VoiceState", "speakable_text", "split_for_speech"]
