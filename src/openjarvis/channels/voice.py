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
import queue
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

# Replies are spoken sentence by sentence so playback starts after the first
# chunk instead of after the whole reply. Mirrors cli/_voice_chat.py.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")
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
# still inside it at the next check.
_BARGE_STT_INTERVAL_SECONDS = 1.0
_BARGE_STT_WINDOW_SECONDS = 3.0
_BARGE_STT_MIN_SECONDS = 1.0
_BARGE_STT_MIN_LEVEL = 300.0  # mean |int16 sample| below this is silence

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
_BARGE_BURST_QUIET_SECONDS = 0.35  # burst ends after this much non-loud audio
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


def split_for_speech(text: str) -> List[str]:
    """Split a reply into sentence-sized chunks for incremental playback."""
    chunks: List[str] = []
    pending = ""
    for sentence in _SENTENCE_BREAK.split(text.strip()):
        pending = f"{pending} {sentence}".strip()
        if len(pending) >= _MIN_SPEECH_CHUNK_CHARS:
            chunks.append(pending)
            pending = ""
    if pending:
        chunks.append(pending)
    return chunks or [text]


def speakable_text(text: str) -> str:
    """Strip markup that must not be read aloud (markdown, code, links)."""
    text = re.sub(r"```[^\n]*\n?.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "lien", text)
    # Headings, bullets and quotes at line starts — but never hyphens inside
    # words ("est-il" must survive).
    text = re.sub(r"(?m)^\s*[#>\-+•*]+\s+", "", text)
    text = re.sub(r"[*_]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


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
        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._start_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._playback_lock = threading.Lock()
        self._wake_lock = threading.RLock()
        self._stt_lock = threading.Lock()

        # Barge-in state: while SPEAKING, a dedicated thread feeds mic frames
        # to the wake detector; a detection sets _speak_abort and the
        # playback loops stop at their next chunk boundary.
        self._speak_abort = threading.Event()
        self._interrupted_at = 0.0
        self._barge_thread: Optional[threading.Thread] = None
        self._barge_stop = threading.Event()
        self._barge_started_at = 0.0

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
        self._follow_up = False
        self._follow_up_barged = False
        self._turn_barged = False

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

    # -- connection lifecycle ---------------------------------------------------

    def connect(self) -> None:
        """Start the always-on listening thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._started_event.clear()
        self._start_error = None
        self._status = ChannelStatus.CONNECTING
        self._state = VoiceState.IDLE
        self._thread = threading.Thread(
            target=self._run, name="voice-channel", daemon=True
        )
        self._thread.start()
        if not self._started_event.wait(timeout=15):
            self._status = ChannelStatus.ERROR
            logger.error("Voice channel startup timed out")
            return
        if self._start_error is not None:
            self._status = ChannelStatus.ERROR
            logger.error("Voice channel failed to start: %s", self._start_error)

    def disconnect(self) -> None:
        """Stop listening and release the microphone."""
        self._stop_event.set()
        self._speak_abort.set()
        self._stop_barge_listener()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        self._thread = None
        self._status = ChannelStatus.DISCONNECTED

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
                ok = True
            except Exception:
                logger.exception("Voice playback failed")
                ok = False
            finally:
                interrupted = was_aborted or self._speak_abort.is_set()
                self._stop_barge_listener()
                # A barge-in earns a short spoken acknowledgement before the
                # follow-up window opens — only on the voice thread, where
                # _after_turn will actually start listening again. The barge
                # listener is re-armed so a second wake word can cut the ack.
                ack = self._voice_cfg.barge_in_ack.strip()
                if (
                    interrupted
                    and ack
                    and self._voice_cfg.follow_up_seconds > 0
                    and not self._stop_event.is_set()
                    and threading.current_thread() is self._thread
                ):
                    self._speak_abort.clear()
                    self._start_barge_listener()
                    try:
                        self._speak(ack)
                    except Exception:
                        logger.debug("Barge-in acknowledgement failed", exc_info=True)
                    finally:
                        self._stop_barge_listener()
                        self._speak_abort.clear()
                # The follow-up command must not be eaten by the anti-feedback
                # gate. The gate is anchored to the moment playback was
                # actually cut — synthesis teardown can take hundreds of ms
                # and would otherwise mute the start of the command.
                if interrupted:
                    remaining = (
                        self._interrupted_at + _BARGE_TAIL_GATE_SECONDS - time.time()
                    )
                    if remaining > 0:
                        self._gate_input(remaining)
                else:
                    self._gate_input(_POST_PLAYBACK_GATE_SECONDS)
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

    def _get_tts(self) -> Any:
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
                    continue
                if captured_at < self._input_gate_until:
                    continue
                if self._state == VoiceState.IDLE:
                    self._feed_idle(pcm)
                elif self._state == VoiceState.LISTENING:
                    self._feed_listening(pcm)
        except Exception:
            logger.exception("Voice loop crashed")
            self._state = VoiceState.ERROR
            self._status = ChannelStatus.ERROR
        finally:
            capture.stop()

    def _feed_idle(self, pcm: bytes) -> None:
        self._preroll.append(pcm)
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
        self._begin_listening(follow_up=False)
        if self._voice_cfg.acknowledgement_beep:
            self._beep()
            self._gate_input(0.25)

    def _feed_listening(self, pcm: bytes) -> None:
        from openjarvis.speech.capture import pcm_rms

        self._utterance.append(pcm)
        if pcm_rms(pcm) > self._voice_cfg.silence_threshold:
            self._speech_started = True
            self._silence_frames = 0
        else:
            self._silence_frames += 1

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
        done = elapsed >= self._voice_cfg.max_utterance_seconds or (
            silence_elapsed >= self._voice_cfg.silence_seconds
        )
        if done:
            frames = self._utterance
            self._utterance = []
            self._handle_utterance(frames)

    def _begin_listening(self, *, follow_up: bool, barged: bool = False) -> None:
        self._utterance = [] if follow_up else list(self._preroll)
        self._preroll.clear()
        self._utterance_started_at = time.monotonic()
        self._speech_started = False
        self._silence_frames = 0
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
        self._set_state(VoiceState.IDLE)

    def _handle_utterance(self, frames: List[bytes]) -> None:
        self._set_state(VoiceState.PROCESSING)
        try:
            text = self._transcribe(frames)
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            self._enter_idle()
            return
        if self._voice_cfg.strip_wake_word:
            text = self._strip_wake_word(text)
        if not text:
            logger.debug("Nothing transcribed — ignoring")
            self._enter_idle()
            return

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
        try:
            for handler in self._handlers:
                try:
                    handler(message)
                except Exception:
                    logger.exception("Voice message handler error")
        finally:
            self.sentence_callback = None
        self._after_turn()

    def _after_turn(self) -> None:
        if self._stop_event.is_set():
            return
        barged = self._turn_barged
        self._turn_barged = False
        if self._voice_cfg.follow_up_seconds > 0:
            self._begin_listening(follow_up=True, barged=barged)
        else:
            self._enter_idle()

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
        if self._barge_phrase():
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

    def _barge_phrase(self) -> str:
        return (self._voice_cfg.barge_in_phrase or "").strip()

    def _barge_listen(self) -> None:
        if self._barge_phrase():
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
        any phrase at the cost of ~one transcription per interval — the
        same trade-off ``_transcribe`` already pays per utterance.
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
                if not burst_pending and now - last_check < _BARGE_STT_INTERVAL_SECONDS:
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
                if self._barge_phrase_match(text):
                    logger.info(
                        "Barge-in: phrase heard during playback (%r)",
                        text.strip(),
                    )
                    self._request_interrupt()
                    return
        except Exception:
            logger.debug("Barge-in listener stopped", exc_info=True)

    def _barge_phrase_match(self, text: str) -> bool:
        """True when ``text`` contains the barge-in phrase as whole words.

        Normalization lowercases, strips punctuation and maps the common
        Whisper spelling "okay" onto "ok", so "OK, stop." and "okay stop"
        both match a configured "ok stop". The space-padded substring check
        keeps matches contiguous and word-boundaried ("book report" cannot
        fire "ok stop").
        """
        phrase = self._barge_phrase()
        if not phrase or not text:
            return False

        def norm(value: str) -> str:
            value = re.sub(r"[^a-z0-9\s]", " ", value.lower())
            value = re.sub(r"\s+", " ", value)
            return re.sub(r"\bokay\b", "ok", value)

        return f" {norm(phrase)} " in f" {norm(text)} "

    def _request_interrupt(self) -> None:
        """Cut the current utterance as soon as possible.

        Sets the abort flag polled by the playback loops — ``play_wav``
        notices it at the next ~100 ms chunk boundary and discards its
        buffer on close, and the streaming path stops between generated
        chunks. The PortAudio stream itself is only aborted by the thread
        that owns it: calling ``abort()`` from this listener while another
        thread sits inside a blocking ``write()`` can hang or crash the
        process, so the flag alone carries the interrupt (~one chunk of
        latency). ``_interrupted_at`` anchors the post-playback input gate
        to the moment the audio actually stopped.
        """
        self._speak_abort.set()
        self._interrupted_at = time.time()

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
        """Remove a leading wake word left over from the preroll audio."""
        name = re.escape(self._voice_cfg.assistant_name.lower())
        pattern = rf"^\s*(?:hey\s+|dis\s+|ok\s+)?{name}\b\s*[,.!?]?\s*"
        return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

    def _speak(self, text: str) -> None:
        from openjarvis.speech._tts_discovery import (
            default_voice_for,
            voice_preferences,
        )
        from openjarvis.speech.voice_io import play_wav

        output_device = self._voice_cfg.output_device or None

        tts = self._get_tts()
        if tts is None:
            raise RuntimeError(
                "No TTS backend available — install the voice extras (kokoro)"
            )
        want_backend, voice_id, speed = voice_preferences(self._get_config())
        active = getattr(tts, "backend_id", "") or ""
        if active != want_backend:
            voice_id = default_voice_for(active)
        synth_kwargs: Dict[str, Any] = {"output_format": "wav", "speed": speed}
        if voice_id:
            synth_kwargs["voice_id"] = voice_id

        stream_fn = getattr(tts, "synthesize_stream", None)
        chunks = [c for c in split_for_speech(speakable_text(text)) if c]
        for index, chunk in enumerate(chunks):
            if self._speak_abort.is_set():
                break
            if stream_fn is not None:
                self._speak_chunk_stream(stream_fn, chunk, synth_kwargs, output_device)
            else:
                result = tts.synthesize(chunk, **synth_kwargs)
                if self._speak_abort.is_set():
                    # Interrupted while this chunk was being synthesized —
                    # don't start playing audio the user already cut.
                    break
                play_wav(
                    result.audio,
                    sample_rate=result.sample_rate,
                    device=output_device,
                    abort_event=self._speak_abort,
                )
            # Punctuation-aware breathing room between sentences. Dead air,
            # not synthesized silence — the TTS never sees it. The wait is
            # abort-aware so a barge-in still cuts instantly during a pause.
            if index < len(chunks) - 1:
                pause = self._sentence_pause_seconds(chunk)
                if pause > 0:
                    self._speak_abort.wait(pause)

    def _speak_chunk_stream(
        self,
        stream_fn: Any,
        text: str,
        synth_kwargs: Dict[str, Any],
        output_device: Any,
    ) -> None:
        """Play one sentence chunk through a streaming TTS backend.

        Audio reaches the speaker after the first generated frame (~100–200 ms
        with Pocket TTS) instead of after the full synthesis, which halves the
        perceived latency on long sentences.
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise RuntimeError(
                "sounddevice is required for voice output. "
                "Install with: pip install sounddevice"
            )

        stream_kwargs = {
            key: value
            for key, value in synth_kwargs.items()
            if key in ("voice_id", "speed")
        }
        sample_rate, chunks = stream_fn(text, **stream_kwargs)
        try:
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=output_device,
            ) as out:
                try:
                    # Prime the fresh stream with ~50 ms of silence: opening a
                    # new PortAudio stream can emit a start pop on some drivers
                    # (codec unmute / buffer prime) right as the first real
                    # samples play — absorb it under silence instead.
                    import numpy as np

                    out.write(np.zeros(int(sample_rate * 0.05), dtype="float32"))
                    for pcm in chunks:
                        if self._speak_abort.is_set():
                            break
                        out.write(pcm)
                except Exception:
                    # A playback failure propagates; the abort path exits
                    # through the flag check above, not an exception.
                    if not self._speak_abort.is_set():
                        raise
                finally:
                    if self._speak_abort.is_set():
                        try:
                            out.abort()
                        except Exception:
                            pass
        finally:
            # Release the TTS generator promptly instead of leaving it
            # suspended until garbage collection.
            close = getattr(chunks, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _speak_stream_sentence(self, text: str) -> bool:
        """Speak one sentence of an LLM-streamed reply.

        Invoked synchronously from ``system.ask(on_sentence=...)`` on the
        voice thread while generation continues on the engine's stream —
        the async pump buffers upcoming tokens, so playback and generation
        overlap instead of running back to back. Returns ``False`` when
        playback was interrupted so the caller can stop generating tokens
        nobody will hear (barge-in).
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
        try:
            with self._playback_lock:
                self._speak(text)
            # Streamed sentences arrive back to back when the LLM is fast;
            # keep the same human rhythm the chunk loop gives blocking
            # replies — scaled by this sentence's own terminal punctuation.
            pause = self._sentence_pause_seconds(text)
            if pause > 0 and not self._speak_abort.is_set():
                self._speak_abort.wait(pause)
        except Exception:
            logger.exception("Streamed speech failed")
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
        try:
            with self._confirm_lock:
                with self._playback_lock:
                    # A stale abort flag (e.g. an earlier barge-in this turn)
                    # must not cut the question itself.
                    self._speak_abort.clear()
                    self._speak(prompt)
                self._gate_input(0.3)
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
            return self._transcribe(frames)
        except Exception:
            logger.exception("Confirmation transcription failed")
            return ""

    def _set_state(self, state: VoiceState) -> None:
        if self._state is state:
            return
        logger.debug("Voice state: %s -> %s", self._state.value, state.value)
        self._state = state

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
