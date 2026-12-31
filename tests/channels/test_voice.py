"""Tests for the always-on VoiceChannel with fully fake audio backends."""

from __future__ import annotations

import os
import queue
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openjarvis.channels._stubs import ChannelStatus
from openjarvis.channels.voice import (
    _BARGE_ACK_PHRASES,
    _SPEECH_STEPS_END,
    _TRANSCRIPT_MAX_ENTRIES,
    VoiceChannel,
    VoiceState,
    _BargeBurstGate,
    _split_oversized,
    speakable_text,
)
from openjarvis.core.config import VoiceChannelConfig
from openjarvis.speech.wake_word import WakeWordDetection

_FRAME = 1280  # samples per frame


def _frame(amplitude: int) -> bytes:
    return struct.pack(f"{_FRAME}h", *([amplitude] * _FRAME))


SILENCE = _frame(0)
SPEECH = _frame(1000)  # above the default 500 RMS silence threshold
WAKE = _frame(2000)  # the fake wake backend treats this as the wake word


class FakeCapture:
    """Scriptable stand-in for MicCapture."""

    def __init__(self) -> None:
        self.frames: "queue.Queue" = queue.Queue()
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def feed(self, pcm: bytes, ts: float | None = None) -> None:
        self.frames.put((pcm, ts if ts is not None else time.time()))

    def read(self, timeout: float = 0.5):
        return self.frames.get(timeout=timeout)

    def flush(self) -> int:
        return 0

    def discard_before(self, timestamp: float) -> int:
        return 0


class FakeWakeBackend:
    """Detects the wake word when it sees a high-amplitude marker frame."""

    def __init__(self) -> None:
        self.reset_count = 0

    def process(self, pcm: bytes):
        samples = struct.unpack(f"{len(pcm) // 2}h", pcm)
        if max(samples) >= 2000:
            return WakeWordDetection(model="hydro", score=0.9)
        return None

    def reset(self) -> None:
        self.reset_count += 1

    def health(self) -> bool:
        return True


class FakeSTT:
    def __init__(self, text: str = "quelle heure est-il ?") -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, audio, *, format="wav", language=None):
        self.calls += 1
        return SimpleNamespace(text=self.text, language=language)


class FakeTTS:
    backend_id = "kokoro"

    def __init__(self) -> None:
        self.synthesized: list[str] = []

    def synthesize(self, text, **kwargs):
        self.synthesized.append(text)
        return SimpleNamespace(audio=b"wav-bytes", sample_rate=24000)


def _voice_config(**overrides) -> VoiceChannelConfig:
    defaults = {
        "silence_seconds": 0.16,  # 2 frames of silence end the utterance
        "startup_timeout_seconds": 1.0,
        "acknowledgement_beep": False,
        "follow_up_seconds": 0.0,
        # Tests opt into the startup greeting explicitly — every connect()
        # would otherwise spend a TTS turn saying hello first.
        "startup_greeting": False,
        # No artificial beat before the barge-in ack — keeps tests fast.
        "barge_in_ack_delay_seconds": 0.0,
        # Legacy silence endpointing: these tests predate the semantic
        # end-of-turn detector and script exact silence frame counts. EOT
        # coverage lives in the dedicated test_voice_eot module.
        "eot_enabled": False,
    }
    defaults.update(overrides)
    return VoiceChannelConfig(**defaults)


def _fake_config(voice_cfg: VoiceChannelConfig) -> SimpleNamespace:
    """Minimal config namespace — keeps tests off the real user config."""
    return SimpleNamespace(
        channel=SimpleNamespace(voice=voice_cfg),
        speech=SimpleNamespace(
            language="fr",
            tts_backend="kokoro",
            voice_id="ff_siwis",
            voice_speed=1.0,
        ),
    )


def _make_channel(monkeypatch, *, stt_text="quelle heure est-il ?", **cfg_overrides):
    played = threading.Event()
    _install_fake_sounddevice(monkeypatch, played)

    capture = FakeCapture()
    stt = FakeSTT(stt_text)
    tts = FakeTTS()
    voice_cfg = _voice_config(**cfg_overrides)
    channel = VoiceChannel(
        config=_fake_config(voice_cfg),
        voice_config=voice_cfg,
        capture=capture,
        wake_backend=FakeWakeBackend(),
        stt_backend=stt,
        tts_backend=tts,
    )
    return channel, capture, stt, tts, played


def _scripted_turn(capture: FakeCapture) -> None:
    for _ in range(3):
        capture.feed(SILENCE)
    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(3):
        capture.feed(SILENCE)


def test_full_turn_end_to_end(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    handled = threading.Event()
    received = []

    def handler(cm):
        received.append(cm)
        handled.set()
        # Mimic what JarvisSystem.wire_channel does with the reply.
        channel.send(cm.conversation_id, "Il est midi.", conversation_id=cm.message_id)

    channel.on_message(handler)
    channel.connect()
    assert channel.status() == ChannelStatus.CONNECTED

    _scripted_turn(capture)

    assert handled.wait(timeout=5), "utterance never reached the handler"
    assert played.wait(timeout=5), "reply was never spoken"
    channel.disconnect()

    assert len(received) == 1
    message = received[0]
    assert message.channel == "voice"
    assert message.content == "quelle heure est-il ?"
    assert stt.calls == 1
    assert any("midi" in chunk for chunk in tts.synthesized)
    assert capture.stopped


def test_startup_greeting_on_first_wake(monkeypatch):
    """startup_greeting stays silent until the first wake word, then speaks
    one random greeting before listening for the command."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, startup_greeting=True
    )
    channel.connect()

    # Nothing is spoken before the first "Hydro".
    time.sleep(0.3)
    assert tts.synthesized == []

    capture.feed(WAKE)

    # The greeting runs on the voice thread: LISTENING is only reached via
    # _greet's SPEAKING cycle followed by _begin_listening, so this state
    # plus synthesized audio means the whole greeting completed.
    deadline = time.time() + 10
    while time.time() < deadline:
        if (
            tts.synthesized
            and played.is_set()
            and channel.voice_state == VoiceState.LISTENING
        ):
            break
        time.sleep(0.02)
    else:
        pytest.fail("startup greeting never completed")

    # Let the no-speech timeout return to IDLE, then wake again: the
    # greeting must not repeat (_greeting_pending was consumed).
    synthesized_after_greeting = len(tts.synthesized)
    deadline = time.time() + 5
    while channel.voice_state != VoiceState.IDLE and time.time() < deadline:
        capture.feed(SILENCE)
        time.sleep(0.05)
    assert channel.voice_state == VoiceState.IDLE
    capture.feed(WAKE)
    time.sleep(0.3)

    channel.disconnect()

    from openjarvis.channels.voice import _GREETING_PHRASES

    spoken = " ".join(tts.synthesized)
    assert sum(phrase in spoken for phrase in _GREETING_PHRASES) == 1
    assert len(tts.synthesized) == synthesized_after_greeting
    assert stt.calls == 0  # a greeting is not a turn — nothing transcribed


def test_no_startup_greeting_when_disabled(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    channel.connect()
    capture.feed(WAKE)
    time.sleep(0.5)
    channel.disconnect()
    assert tts.synthesized == []


def test_wake_word_stripped_from_transcript(monkeypatch):
    channel, capture, stt, _, _ = _make_channel(
        monkeypatch, stt_text="Hydro, allume la lumière"
    )
    received = []
    channel.on_message(lambda cm: received.append(cm))
    channel.connect()
    _scripted_turn(capture)

    deadline = time.time() + 5
    while not received and time.time() < deadline:
        time.sleep(0.02)
    channel.disconnect()
    assert received and received[0].content == "allume la lumière"


def test_empty_transcript_not_dispatched(monkeypatch):
    channel, capture, stt, _, _ = _make_channel(monkeypatch, stt_text="Hydro")
    received = []
    channel.on_message(lambda cm: received.append(cm))
    channel.connect()
    _scripted_turn(capture)

    time.sleep(1.0)  # the turn fully processes but dispatches nothing
    channel.disconnect()
    assert stt.calls == 1
    assert received == []


def test_no_detection_without_wake_word(monkeypatch):
    channel, capture, stt, _, _ = _make_channel(monkeypatch)
    channel.connect()
    for _ in range(5):
        capture.feed(SPEECH)  # loud audio, but never the wake marker
    time.sleep(0.5)
    channel.disconnect()
    assert stt.calls == 0


def test_always_listening_skips_wake_after_first_activation(monkeypatch):
    """always_listening: the wake word activates the session once; idle then
    exits on sustained speech alone — no second "hydro" needed."""
    channel, capture, stt, _, _ = _make_channel(monkeypatch, always_listening=True)
    received = []
    channel.on_message(lambda cm: received.append(cm))
    channel.connect()

    # Before the first wake the idle loop is still wake-gated: loud speech
    # alone must not open a turn.
    for _ in range(10):
        capture.feed(SPEECH)
    time.sleep(0.5)
    assert stt.calls == 0
    assert channel.voice_state == VoiceState.IDLE

    # First activation still needs the wake marker.
    _scripted_turn(capture)
    deadline = time.time() + 5
    while not received and time.time() < deadline:
        time.sleep(0.02)
    assert len(received) == 1
    # follow_up_seconds=0 -> _enter_idle right after the turn; wait for the
    # bookkeeping to land back in IDLE before feeding the next utterance.
    deadline = time.time() + 5
    while channel.voice_state != VoiceState.IDLE and time.time() < deadline:
        time.sleep(0.02)
    assert channel.voice_state == VoiceState.IDLE

    # A short blip below the ~0.4 s confirm window must not open a turn.
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(3):
        capture.feed(SILENCE)
    time.sleep(0.4)
    assert channel.voice_state == VoiceState.IDLE
    assert stt.calls == 1

    # Sustained speech — no WAKE frame — opens the next turn by itself.
    for _ in range(8):
        capture.feed(SPEECH)
    for _ in range(4):
        capture.feed(SILENCE)
    deadline = time.time() + 5
    while len(received) < 2 and time.time() < deadline:
        time.sleep(0.02)
    channel.disconnect()

    assert len(received) == 2
    assert stt.calls == 2


def test_farewell_text_variants(monkeypatch):
    """exit_reply: empty draws from the built-in pool, a string is verbatim,
    a list picks randomly, an empty list exits silently."""
    from openjarvis.channels.voice import _FAREWELL_PHRASES

    channel, _, _, _, _ = _make_channel(monkeypatch)

    channel._voice_cfg.exit_reply = ""
    assert channel._farewell_text() in _FAREWELL_PHRASES

    channel._voice_cfg.exit_reply = "Au revoir, monsieur."
    assert channel._farewell_text() == "Au revoir, monsieur."

    channel._voice_cfg.exit_reply = ["Bye.", "See you."]
    assert channel._farewell_text() in {"Bye.", "See you."}

    channel._voice_cfg.exit_reply = []
    assert channel._farewell_text() == ""


def test_exit_phrase_shuts_down_channel(monkeypatch):
    """exit_phrase: the shutdown command matches on the raw transcript —
    wake word included — nothing is dispatched, and the channel exits."""
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch,
        stt_text="hydro out",
        exit_phrase="hydro out",
        exit_reply="Goodbye, sir.",
    )
    received = []
    channel.on_message(lambda cm: received.append(cm))
    channel.connect()

    _scripted_turn(capture)

    assert channel.exit_requested.wait(timeout=5), "exit phrase never fired"
    channel.disconnect()

    assert received == []  # the command never reached the agent
    assert stt.calls == 1
    assert any("Goodbye" in chunk for chunk in tts.synthesized)
    assert channel.status() == ChannelStatus.DISCONNECTED


def test_exit_phrase_during_playback_shuts_down(monkeypatch):
    """An exit phrase heard by the barge-in STT listener cuts playback and
    shuts the channel down — no ack, no follow-up window."""
    # Same cadence shrink as the barge-in phrase tests: speech-only audio
    # never forms a burst, so checks ride the (stretched) idle interval.
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",  # phrase mode → STT checks run
        exit_phrase="echo out",
        exit_reply="Goodbye, sir.",
        stt_text="hello",
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)  # turn transcript is "hello" → reply plays

    _wait_for_barge_listener(channel)
    time.sleep(0.05)  # let the listener drain to live audio
    stt.text = "echo out"  # barge-in checks now hear the exit phrase
    for _ in range(14):  # ~1.1 s of speech — past the 1 s minimum window
        capture.feed(SPEECH)
        time.sleep(0.08)

    assert channel.exit_requested.wait(
        timeout=5
    ), "exit phrase during playback never fired"
    channel.disconnect()

    assert played.is_set()
    assert tts.synthesized[-1] == "Goodbye, sir."  # farewell last — no ack
    assert channel.status() == ChannelStatus.DISCONNECTED


def test_input_gated_after_playback(monkeypatch):
    channel, capture, _, _, played = _make_channel(monkeypatch)

    def handler(cm):
        channel.send(cm.conversation_id, "Oui ?", conversation_id=cm.message_id)

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)
    assert played.wait(timeout=5)

    # Frames captured while the assistant was speaking must be ignored:
    # the gate timestamp is in the future right after playback.
    deadline = time.time() + 2
    while channel._input_gate_until == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert channel._input_gate_until > time.time()
    channel.disconnect()


def test_mute_pauses_detection(monkeypatch):
    channel, capture, stt, _, _ = _make_channel(monkeypatch)
    channel.connect()
    channel.mute()
    assert channel.voice_state == VoiceState.MUTED
    _scripted_turn(capture)
    time.sleep(0.5)
    channel.unmute()
    assert channel.voice_state == VoiceState.IDLE
    channel.disconnect()
    assert stt.calls == 0


def test_send_returns_false_when_disconnected(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch)
    assert channel.send("voice", "bonjour") is False
    assert tts.synthesized == []


def test_send_empty_content_is_noop(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch)
    channel.connect()
    assert channel.send("voice", "   ") is True
    channel.disconnect()
    assert tts.synthesized == []


def test_follow_up_listening_after_reply(monkeypatch):
    channel, capture, stt, _, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0
    )

    def handler(cm):
        channel.send(cm.conversation_id, "Voilà.", conversation_id=cm.message_id)

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)
    assert played.wait(timeout=5)

    deadline = time.time() + 5
    while time.time() < deadline:
        if channel.voice_state == VoiceState.LISTENING:
            break
        time.sleep(0.02)
    state_after_turn = channel.voice_state
    channel.disconnect()
    assert state_after_turn == VoiceState.LISTENING


def test_strip_wake_word_variants(monkeypatch):
    channel, _, _, _, _ = _make_channel(monkeypatch)
    strip = channel._strip_wake_word
    assert strip("Hydro, quelle heure est-il ?") == "quelle heure est-il ?"
    assert strip("hey hydro allume la lumière") == "allume la lumière"
    assert strip("Dis Hydro ! éteins tout") == "éteins tout"
    assert strip("quelle heure est-il ?") == "quelle heure est-il ?"
    assert strip("hydroponie est un mot") == "hydroponie est un mot"


def test_strip_wake_word_wake_up_variants(monkeypatch):
    channel, _, _, _, _ = _make_channel(monkeypatch)
    strip = channel._strip_wake_word
    assert strip("wake up hydro, what time is it?") == "what time is it?"
    assert strip("Wake Up Hydro what time is it") == "what time is it"
    assert strip("wake-up hydro, lights on") == "lights on"
    assert strip("up hydro what time is it") == "what time is it"
    assert strip("wake hydro what time is it") == "what time is it"
    assert strip("wake up hydro") == ""
    assert strip("wake up the computer") == "wake up the computer"
    assert strip("what time is it") == "what time is it"


def test_speakable_text_strips_markup():
    assert speakable_text("**Bonjour** `monde`") == "Bonjour monde"
    assert speakable_text("Vois [ce lien](https://x.y) ici") == "Vois ce lien ici"
    text = speakable_text("Texte\n```python\ndef foo(): pass\n```\nfin")
    assert "def foo" not in text
    assert speakable_text("# Titre\n- item") == "Titre item."


def test_speakable_text_flattens_lists():
    assert speakable_text("- alpha\n- beta\n- gamma") == "alpha, beta, gamma."
    assert speakable_text("1. first\n2. second") == "first, second."
    assert speakable_text("1) first\n2) second") == "first, second."
    assert speakable_text("- item") == "item."
    assert speakable_text("- [ ] à faire\n- [x] fait") == "à faire, fait."
    text = speakable_text("Intro.\n- a\n- b\n\nSuite.")
    assert "a, b." in text
    assert text.startswith("Intro.")
    assert text.endswith("Suite.")
    # Decimals and years are not list markers.
    assert speakable_text("1.5 million et 2024. année") == "1.5 million et 2024. année"
    # Trailing item periods are not read as "point" mid-enumeration.
    assert speakable_text("- premier.\n- second.") == "premier, second."


def test_speakable_text_list_items_keep_inner_punctuation():
    text = speakable_text("- le digest du matin, à sept heures\n- le watcher Echo")
    assert text == "le digest du matin, à sept heures, le watcher Echo."


def test_speakable_text_verbalizes_units():
    assert speakable_text("2 tbsp sugar") == "2 tablespoons sugar"
    assert speakable_text("1 tbsp sugar") == "1 tablespoon sugar"
    assert speakable_text("1 tsp vanilla") == "1 teaspoon vanilla"
    assert speakable_text("250 ml milk") == "250 milliliters milk"
    assert speakable_text("250ml milk") == "250 milliliters milk"
    assert speakable_text("5 oz butter") == "5 ounces butter"
    assert speakable_text("1 oz butter") == "1 ounce butter"
    assert speakable_text("2 lbs flour") == "2 pounds flour"
    assert speakable_text("1 lb flour") == "1 pound flour"
    assert speakable_text("100 g sugar") == "100 grams sugar"
    assert speakable_text("3 kg potatoes") == "3 kilograms potatoes"
    assert speakable_text("10 mg per dose") == "10 milligrams per dose"
    assert speakable_text("2 cl syrup") == "2 centiliters syrup"
    assert speakable_text("20 cm wide") == "20 centimeters wide"
    assert speakable_text("5 mm thick") == "5 millimeters thick"
    assert speakable_text("2 km away") == "2 kilometers away"


def test_speakable_text_verbalizes_degrees():
    assert speakable_text("bake at 350°F") == "bake at 350 degrees Fahrenheit"
    assert speakable_text("preheat to 180 °C") == "preheat to 180 degrees Celsius"
    assert speakable_text("it is 20°c outside") == "it is 20 degrees Celsius outside"


def test_speakable_text_units_false_positives_untouched():
    # 5G cellular must survive — the uppercase G is not a gram.
    assert speakable_text("the 5G network is fast") == "the 5G network is fast"
    # No quantity, no expansion.
    assert speakable_text("the ml label on the bottle") == "the ml label on the bottle"
    # Plain prose without units is untouched.
    text = "mix well and rest for 30 minutes"
    assert speakable_text(text) == text
    # Decimals stay decimals.
    assert speakable_text("1.5 million users") == "1.5 million users"


def test_split_for_speech_does_not_cut_ordinals():
    from openjarvis.channels.voice import _sentence_pieces, split_for_speech

    # One-line enumerations escape _flatten_lists (no newlines); the
    # ordinal skip is what keeps "1." from reaching TTS standalone there.
    pieces = _sentence_pieces("1. premier point. 2. second point.")
    assert pieces == ["1. premier point.", "2. second point."]
    assert not any(p.strip().rstrip(".").isdigit() for p in pieces)

    chunks = split_for_speech("1. premier point. 2. second point.")
    assert not any(c.strip() in {"1.", "2."} for c in chunks)
    assert "premier point" in " ".join(chunks)

    # Documented tradeoff: a real sentence ending in a small number glues
    # into the next one — one utterance instead of two, but the number is
    # never read aloud as a bare "twelve point" either. _sentence_pieces
    # runs on whitespace-collapsed text (post speakable_text), so unlike
    # the streaming SentenceEmitter it cannot restrict ordinals to line
    # starts.
    pieces = _sentence_pieces("Il en reste 12. On continue.")
    assert pieces == ["Il en reste 12. On continue."]


def _tool_event(tool: str):
    return SimpleNamespace(data={"tool": tool})


def _wait_synthesis(tts, timeout: float = 3.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline and not tts.synthesized:
        time.sleep(0.02)
    return bool(tts.synthesized)


def test_tool_filler_speaks_during_silent_tool_call(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.05)
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("web_search"))
    try:
        assert _wait_synthesis(tts), "filler was never synthesized"
        from openjarvis.channels.voice import _TOOL_FILLER_PHRASES

        assert tts.synthesized[0] in _TOOL_FILLER_PHRASES
    finally:
        channel.disconnect()


def test_tool_filler_respects_bus_wiring(monkeypatch):
    from openjarvis.core.events import EventBus, EventType

    bus = EventBus()
    voice_cfg = _voice_config(tool_filler_seconds=0.05)
    _install_fake_sounddevice(monkeypatch, threading.Event())
    tts = FakeTTS()
    channel = VoiceChannel(
        bus=bus,
        config=_fake_config(voice_cfg),
        voice_config=voice_cfg,
        capture=FakeCapture(),
        wake_backend=FakeWakeBackend(),
        stt_backend=FakeSTT(),
        tts_backend=tts,
    )
    channel._set_state(VoiceState.PROCESSING)
    bus.publish(EventType.TOOL_CALL_START, {"tool": "memory_search"})
    try:
        assert _wait_synthesis(tts), "bus-published tool call never filled"
    finally:
        channel.disconnect()


def test_tool_filler_disabled_by_zero_delay(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.0)
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("web_search"))
    time.sleep(0.3)
    channel.disconnect()
    assert tts.synthesized == []


def test_tool_filler_skips_pipeline_tools(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.05)
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("think"))
    time.sleep(0.3)
    channel.disconnect()
    assert tts.synthesized == []


def test_tool_filler_not_armed_outside_a_turn(monkeypatch):
    """Background managed-agent ticks publish the same events; with no voice
    turn active (state IDLE) they must never produce speech."""
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.05)
    assert channel.voice_state == VoiceState.IDLE
    channel._on_tool_fill_start(_tool_event("web_search"))
    time.sleep(0.3)
    channel.disconnect()
    assert tts.synthesized == []


def test_tool_filler_cancelled_when_tool_ends_fast(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.3)
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("web_search"))
    time.sleep(0.05)
    channel._on_tool_fill_end(_tool_event("web_search"))
    time.sleep(0.5)
    channel.disconnect()
    assert tts.synthesized == []


def test_tool_filler_fires_at_most_once_per_turn(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.05)
    channel._set_state(VoiceState.PROCESSING)
    try:
        channel._on_tool_fill_start(_tool_event("web_search"))
        assert _wait_synthesis(tts)
        first_count = len(tts.synthesized)
        # A second long-running tool in the same turn must not add another
        # beat — one filler per turn is the noise ceiling.
        channel._on_tool_fill_start(_tool_event("memory_search"))
        time.sleep(0.4)
        assert len(tts.synthesized) == first_count
    finally:
        channel.disconnect()


def test_tool_filler_suppressed_while_speech_inflight(monkeypatch):
    channel, _, _, tts, _ = _make_channel(monkeypatch, tool_filler_seconds=0.05)
    channel._set_state(VoiceState.PROCESSING)
    # Simulate the model's own narration already queued for playback.
    with channel._speech_cond:
        channel._speech_inflight = 1
    channel._on_tool_fill_start(_tool_event("web_search"))
    time.sleep(0.3)
    try:
        assert tts.synthesized == []
    finally:
        with channel._speech_cond:
            channel._speech_inflight = 0
        channel.disconnect()


def test_tool_filler_custom_string_spoken_verbatim(monkeypatch):
    channel, _, _, tts, _ = _make_channel(
        monkeypatch,
        tool_filler_seconds=0.05,
        tool_fillers="Un instant, je regarde.",
    )
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("web_search"))
    try:
        assert _wait_synthesis(tts)
        assert tts.synthesized[0] == "Un instant, je regarde."
    finally:
        channel.disconnect()


def test_tool_filler_empty_list_silences_fillers(monkeypatch):
    channel, _, _, tts, _ = _make_channel(
        monkeypatch, tool_filler_seconds=0.05, tool_fillers=[]
    )
    channel._set_state(VoiceState.PROCESSING)
    channel._on_tool_fill_start(_tool_event("web_search"))
    time.sleep(0.3)
    channel.disconnect()
    assert tts.synthesized == []


def test_speakable_text_flattens_markdown_tables():
    table = (
        "Voici le comparatif.\n"
        "| Issue | Le Pen | Attal |\n"
        "|-------|--------|-------|\n"
        "| Immigration | Frontières | Régularisation |\n"
        "| Économie | Protectionnisme | Compétitivité |\n"
    )
    text = speakable_text(table)
    assert "|" not in text
    assert "---" not in text
    assert "Issue, Le Pen, Attal." in text
    assert "Immigration, Frontières, Régularisation." in text
    assert "Économie, Protectionnisme, Compétitivité." in text


def test_split_oversized_splits_at_clause_boundaries():
    sentence = (
        "Voici une phrase très longue qui dépasse la limite de caractères "
        "pour tester la coupure, avec une virgule stratégique, puis continue "
        "encore et encore jusqu'à dépasser la borne fatale du chunk."
    )
    pieces = _split_oversized(sentence, 80)
    assert len(pieces) > 1
    assert all(len(p) <= 80 for p in pieces)
    assert any(p.endswith(",") for p in pieces[:-1])
    assert sentence.split() == " ".join(pieces).split()


def test_split_oversized_hard_cuts_without_boundaries():
    pieces = _split_oversized("x" * 250, 100)
    assert [len(p) for p in pieces] == [100, 100, 50]
    assert "".join(pieces) == "x" * 250


def test_split_oversized_passthrough_when_under_cap():
    assert _split_oversized("Court.", 200) == ["Court."]
    assert _split_oversized("Long.", 0) == ["Long."]


def test_config_section_parses(tmp_path):
    from openjarvis.core.config import load_config

    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "[channel]\n"
        'default_channel = "voice"\n'
        "\n"
        "[channel.voice]\n"
        'assistant_name = "Hydro"\n'
        'wake_model_path = "~/hydro.onnx"\n'
        "wake_threshold = 0.7\n"
        "silence_seconds = 0.9\n"
        "barge_in = false\n"
        'barge_in_ack = "Oui ?"\n'
        "barge_in_ack_semitones = -2.5\n"
        "barge_in_ack_delay_seconds = 1.25\n"
        "barge_in_timeout_seconds = 3.5\n"
        'barge_in_phrase = "stop net"\n'
        "startup_greeting = false\n"
        "always_listening = true\n"
        "idle_speech_threshold = 1200\n"
        'exit_phrase = "hydro out"\n'
        'exit_reply = "Au revoir, monsieur."\n'
    )
    config = load_config(path=config_file)
    assert config.channel.voice.assistant_name == "Hydro"
    assert config.channel.voice.wake_model_path == "~/hydro.onnx"
    assert config.channel.voice.wake_threshold == pytest.approx(0.7)
    assert config.channel.voice.silence_seconds == pytest.approx(0.9)
    assert config.channel.voice.barge_in is False
    assert config.channel.voice.barge_in_ack == "Oui ?"
    assert config.channel.voice.barge_in_ack_semitones == pytest.approx(-2.5)
    assert config.channel.voice.barge_in_ack_delay_seconds == pytest.approx(1.25)
    assert config.channel.voice.barge_in_timeout_seconds == pytest.approx(3.5)
    assert config.channel.voice.barge_in_phrase == "stop net"
    assert config.channel.voice.startup_greeting is False
    assert config.channel.voice.always_listening is True
    assert config.channel.voice.idle_speech_threshold == 1200
    assert config.channel.voice.exit_phrase == "hydro out"
    assert config.channel.voice.exit_reply == "Au revoir, monsieur."
    assert VoiceChannelConfig().barge_in is True
    assert VoiceChannelConfig().barge_in_ack == ""
    assert VoiceChannelConfig().barge_in_ack_semitones == 0.0
    assert VoiceChannelConfig().barge_in_ack_delay_seconds == pytest.approx(0.6)
    assert VoiceChannelConfig().barge_in_timeout_seconds == pytest.approx(2.0)
    assert VoiceChannelConfig().barge_in_phrase == ""
    assert VoiceChannelConfig().startup_greeting is True
    assert VoiceChannelConfig().always_listening is False
    assert VoiceChannelConfig().idle_speech_threshold == 0
    assert VoiceChannelConfig().exit_phrase == ""
    assert VoiceChannelConfig().exit_reply == ""


def test_config_barge_in_phrase_accepts_list(tmp_path):
    """``barge_in_phrase`` also takes a TOML array for several triggers."""
    from openjarvis.core.config import load_config

    config_file = tmp_path / "config.toml"
    config_file.write_text(
        '[channel.voice]\nbarge_in_phrase = ["ok stop", "attends", "stop net"]\n'
    )
    config = load_config(path=config_file)
    assert config.channel.voice.barge_in_phrase == [
        "ok stop",
        "attends",
        "stop net",
    ]


# ---------------------------------------------------------------------------
# Streaming TTS playback (Pocket TTS capability)
# ---------------------------------------------------------------------------


class FakeStreamingTTS(FakeTTS):
    """TTS backend exposing the optional synthesize_stream capability."""

    backend_id = "kokoro"

    def __init__(self) -> None:
        super().__init__()
        self.streamed: list[tuple[str, dict]] = []

    def synthesize_stream(self, text, **kwargs):
        import numpy as np

        self.streamed.append((text, kwargs))

        def _chunks():
            for _ in range(2):
                yield np.full(800, 0.1, dtype=np.float32)

        return 24000, _chunks()


class FakeOutputStream:
    """sounddevice.OutputStream stand-in capturing written frames.

    ``played_event`` is set on the first write containing audible (non-zero)
    samples — the 50 ms priming silence does not count. ``write_gate``, when
    set to a threading.Event, makes the first audible write block until the
    event fires: that is how barge-in tests hold playback open long enough
    for the interrupt to land.
    """

    instances: list = []
    played_event = None
    write_gate = None
    _gate_used = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.writes: list = []
        self.closed = False
        self.aborted = False
        self.stopped = False
        FakeOutputStream.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        self.stopped = False

    def stop(self):
        self.stopped = True

    def write(self, pcm):
        self.writes.append(pcm)
        try:
            import numpy as np

            audible = np.asarray(pcm).size > 0 and bool(np.asarray(pcm).any())
        except Exception:
            audible = True
        if not audible:
            return
        if FakeOutputStream.played_event is not None:
            FakeOutputStream.played_event.set()
        if FakeOutputStream.write_gate is not None and not FakeOutputStream._gate_used:
            FakeOutputStream._gate_used = True
            FakeOutputStream.write_gate.wait(timeout=5)

    def abort(self):
        self.aborted = True
        self.stopped = True

    def close(self):
        self.closed = True
        self.stopped = True


def _install_fake_sounddevice(monkeypatch, played=None):
    """Route every OutputStream through FakeOutputStream for the test."""
    import sys

    FakeOutputStream.instances = []
    FakeOutputStream.played_event = played
    FakeOutputStream.write_gate = None
    FakeOutputStream._gate_used = False
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            OutputStream=FakeOutputStream,
            play=lambda *a, **k: None,
            wait=lambda *a, **k: None,
        ),
    )


def _fake_sounddevice(monkeypatch):
    _install_fake_sounddevice(monkeypatch)


def test_speak_uses_streaming_when_backend_supports_it(monkeypatch):
    _fake_sounddevice(monkeypatch)
    channel, _, _, _, _ = _make_channel(monkeypatch)
    tts = FakeStreamingTTS()
    channel._tts_backend = tts

    channel._speak("Bonjour Fred. Il est midi et demi, tout va bien.")

    assert tts.synthesized == [], "non-streaming path must not be used"
    assert len(tts.streamed) >= 1
    stream = FakeOutputStream.instances[0]
    assert stream.kwargs["samplerate"] == 24000
    assert stream.kwargs["channels"] == 1
    # First write primes the stream with silence (start-pop absorption),
    # then both audio chunks are written.
    assert len(stream.writes) == 3

    assert stream.writes[0].shape[0] == int(24000 * 0.05)
    assert not stream.writes[0].any()
    # The shared stream outlives a single _speak call AND state changes —
    # leaving SPEAKING only stops it; it is released on disconnect.
    assert not stream.closed
    channel._set_state(VoiceState.SPEAKING)
    channel._set_state(VoiceState.LISTENING)
    assert not stream.closed
    assert stream.stopped
    channel._speech_out.close()
    assert stream.closed


def test_speak_reuses_one_stream_across_sentence_chunks(monkeypatch):
    """Multi-sentence replies must not reopen PortAudio per chunk — the
    per-sentence stream open/close was the audible stutter at boundaries."""
    import numpy as np

    _fake_sounddevice(monkeypatch)
    channel, _, _, _, _ = _make_channel(monkeypatch, sentence_pause_ms=150)
    tts = FakeStreamingTTS()
    channel._tts_backend = tts

    channel._speak(
        "Première phrase suffisamment longue pour former un chunk. "
        "Deuxième phrase également suffisamment longue pour un autre chunk. "
        "Troisième phrase pour bien mesurer le nombre de chunks."
    )

    assert len(FakeOutputStream.instances) == 1
    stream = FakeOutputStream.instances[0]
    # 1 priming silence + 2 audio chunks x 3 sentences + pause silences.
    assert len(stream.writes) > 7
    silence_writes = [
        w for w in stream.writes[1:] if w.size and not np.asarray(w).any()
    ]
    assert len(silence_writes) >= 2  # one pause between each pair of chunks
    channel._speech_out.close()


def test_speak_stream_kwargs_exclude_output_format(monkeypatch):
    _fake_sounddevice(monkeypatch)
    channel, _, _, _, _ = _make_channel(monkeypatch)
    tts = FakeStreamingTTS()
    channel._tts_backend = tts

    channel._speak("Une seule phrase suffisamment longue pour tenir.")

    _, kwargs = tts.streamed[0]
    assert kwargs.get("voice_id") == "ff_siwis"
    assert kwargs.get("speed") == 1.0
    assert "output_format" not in kwargs


def test_speak_falls_back_to_buffered_playback_without_streaming(monkeypatch):
    channel, _, _, tts, played = _make_channel(monkeypatch)
    # FakeTTS has no synthesize_stream — the buffered path must run.
    assert not hasattr(tts, "synthesize_stream")
    channel._speak("Une seule phrase suffisamment longue pour tenir.")
    assert tts.synthesized
    assert played.wait(timeout=1)


# ---------------------------------------------------------------------------
# Barge-in: saying the wake word while Hydro speaks cuts the reply short
# ---------------------------------------------------------------------------


def _wait_for_barge_listener(channel, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        thread = channel._barge_thread
        if thread is not None and thread.is_alive():
            return
        time.sleep(0.01)
    raise AssertionError("barge-in listener never started")


def _blocking_reply_play(monkeypatch, channel, played):
    """Hold the first audible write until the barge-in aborts playback;
    later audio (the ack, follow-up replies) plays immediately."""
    FakeOutputStream.write_gate = channel._speak_abort
    return []


def _wait_for_listening(channel, timeout=5):
    deadline = time.time() + timeout
    while channel.voice_state != VoiceState.LISTENING and time.time() < deadline:
        time.sleep(0.02)
    assert channel.voice_state == VoiceState.LISTENING


def test_barge_in_wake_word_interrupts_reply(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_ack_delay_seconds=0.05,  # exercises the pre-ack beat
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Première réponse assez longue pour être découpée. "
            "Deuxième phrase également suffisamment longue pour compter.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)  # let the listener drain to live audio
    capture.feed(WAKE)

    _wait_for_listening(channel)
    abort_cleared = not channel._speak_abort.is_set()  # consumed by the ack
    channel.disconnect()

    assert played.is_set()
    assert abort_cleared
    assert channel.voice_state == VoiceState.LISTENING
    # The reply was cut during its first sentence, the acknowledgement was
    # spoken, and the follow-up window is open for the next command. The
    # producer may already have synthesized the second sentence — playback
    # is what the abort actually stops.
    assert tts.synthesized[-1] in _BARGE_ACK_PHRASES
    assert stt.calls == 1


def test_barge_in_ignores_audio_queued_before_playback(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0
    )
    release = threading.Event()
    FakeOutputStream.write_gate = release

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    # A wake word captured before playback started (e.g. spoken while the
    # agent was still thinking) must not count as an interruption.
    capture.feed(WAKE, ts=time.time() - 60)
    time.sleep(0.5)
    assert not channel._speak_abort.is_set()

    release.set()
    deadline = time.time() + 5
    while channel.voice_state == VoiceState.SPEAKING and time.time() < deadline:
        time.sleep(0.02)
    assert played.is_set()
    assert not channel._speak_abort.is_set()
    channel.disconnect()


def test_barge_in_can_be_disabled(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, barge_in=False, follow_up_seconds=15.0
    )
    release = threading.Event()
    FakeOutputStream.write_gate = release

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    assert played.wait(timeout=5)
    assert channel.voice_state == VoiceState.SPEAKING
    assert channel._barge_thread is None

    capture.feed(WAKE)
    time.sleep(0.4)
    assert not channel._speak_abort.is_set()

    release.set()
    channel.disconnect()
    assert played.is_set()


def test_barge_in_ack_can_be_disabled(monkeypatch):
    """An empty barge_in_ack list cuts playback without the acknowledgement."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0, barge_in_ack=[]
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    capture.feed(WAKE)

    _wait_for_listening(channel)
    abort_still_set = channel._speak_abort.is_set()  # no ack consumed it
    channel.disconnect()

    assert played.is_set()
    assert abort_still_set
    assert len(tts.synthesized) == 1


def test_barge_ack_text_resolution(monkeypatch):
    """``barge_in_ack`` resolution: unset -> built-in pool, string ->
    verbatim, list -> random pick, empty list -> no acknowledgement."""
    channel, *_ = _make_channel(monkeypatch)
    assert channel._barge_ack_text() in _BARGE_ACK_PHRASES

    channel, *_ = _make_channel(monkeypatch, barge_in_ack="Oui ?")
    assert channel._barge_ack_text() == "Oui ?"

    channel, *_ = _make_channel(monkeypatch, barge_in_ack=["Un.", "Deux."])
    assert channel._barge_ack_text() in ("Un.", "Deux.")

    channel, *_ = _make_channel(monkeypatch, barge_in_ack=[])
    assert channel._barge_ack_text() == ""


def _barged_turn(monkeypatch, channel, capture, played):
    """Scripted turn → reply → wake word mid-playback → follow-up LISTENING."""
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)
    _wait_for_barge_listener(channel)
    time.sleep(0.05)  # let the listener drain to live audio
    capture.feed(WAKE)
    _wait_for_listening(channel)


def test_barge_in_followup_times_out_quickly(monkeypatch):
    """After 'Yes, sir?' silence must return to idle on barge_in_timeout_seconds,
    not on the much longer follow_up_seconds used for full replies."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0, barge_in_timeout_seconds=0.3
    )
    _barged_turn(monkeypatch, channel, capture, played)

    deadline = time.time() + 5
    while channel.voice_state == VoiceState.LISTENING and time.time() < deadline:
        capture.feed(SILENCE)
        time.sleep(0.02)
    channel.disconnect()

    assert channel.voice_state == VoiceState.IDLE


def test_barge_in_timeout_disabled_keeps_follow_up_window(monkeypatch):
    """barge_in_timeout_seconds <= 0 falls back to follow_up_seconds."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0, barge_in_timeout_seconds=0.0
    )
    _barged_turn(monkeypatch, channel, capture, played)

    # Well past the would-be 0.3 s short timeout but far below 15 s: the
    # follow-up window must still be open.
    deadline = time.time() + 0.8
    while time.time() < deadline:
        capture.feed(SILENCE)
        time.sleep(0.02)
    assert channel.voice_state == VoiceState.LISTENING
    channel.disconnect()


def test_barge_in_followup_still_accepts_prompt_speech(monkeypatch):
    """Speech started within the short timeout is transcribed normally."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0, barge_in_timeout_seconds=2.0
    )
    _barged_turn(monkeypatch, channel, capture, played)

    # The ack's own tail is gated for ~_POST_PLAYBACK_GATE_SECONDS after it
    # ends — speech must arrive after that or its onset is eaten.
    time.sleep(0.7)
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(3):
        capture.feed(SILENCE)

    deadline = time.time() + 5
    while stt.calls < 2 and time.time() < deadline:
        time.sleep(0.02)
    channel.disconnect()

    assert stt.calls == 2


def test_barge_in_phrase_interrupts_reply(monkeypatch):
    """With barge_in_phrase set, the STT keyword — not the wake model —
    cuts playback: a transcript containing the phrase aborts the reply."""
    # Speech-only audio never forms a burst (baseline ≈ speech level), so
    # checks ride the idle cadence — shrink both intervals to fit the
    # test window (the seed phase counts as "recent" and uses the fast one).
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="ok stop",
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)  # let the listener drain to live audio
    # Feed at real-time pace: checks are spaced by wall-clock interval, so
    # compressed audio would never reach the first periodic check.
    for _ in range(14):  # ~1.1 s of speech — past the 1 s minimum window
        capture.feed(SPEECH)
        time.sleep(0.08)

    _wait_for_listening(channel)
    channel.disconnect()

    assert played.is_set()
    assert channel.voice_state == VoiceState.LISTENING
    assert tts.synthesized[-1] in _BARGE_ACK_PHRASES
    assert stt.calls >= 2  # utterance + at least one barge-in check


def test_barge_in_phrase_list_interrupts_reply(monkeypatch):
    """Any phrase in a configured list cuts playback — here the second
    entry fires, proving the listener is not bound to the first string."""
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase=["ok stop", "attends"],
        stt_text="attends",
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    for _ in range(14):  # ~1.1 s of speech — past the 1 s minimum window
        capture.feed(SPEECH)
        time.sleep(0.08)

    _wait_for_listening(channel)
    channel.disconnect()

    assert played.is_set()
    assert channel.voice_state == VoiceState.LISTENING
    assert tts.synthesized[-1] in _BARGE_ACK_PHRASES
    assert stt.calls >= 2


def test_barge_in_ack_uses_configured_pitch(monkeypatch):
    """``barge_in_ack_semitones`` reaches the ack's audio only — the reply
    itself must keep the natural pitch."""
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    shifted = []
    import openjarvis.speech.voice_io as voice_io

    real_pitch_shift = voice_io.pitch_shift

    def spy(samples, semitones, sample_rate):
        shifted.append(semitones)
        return real_pitch_shift(samples, semitones, sample_rate)

    monkeypatch.setattr(voice_io, "pitch_shift", spy)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        barge_in_ack_semitones=-3.0,
        stt_text="ok stop",
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    for _ in range(14):
        capture.feed(SPEECH)
        time.sleep(0.08)

    _wait_for_listening(channel)
    channel.disconnect()

    assert played.is_set()
    assert shifted and all(s == -3.0 for s in shifted)


def test_barge_in_phrase_ignores_unrelated_transcript(monkeypatch):
    """A transcript without the phrase must not cut the reply — proof the
    wake-word model is not consulted at all in phrase mode."""
    # Speech-only audio never forms a burst — checks ride the idle cadence;
    # shrink the intervals so they still fire inside the test window.
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="what time is it",
    )
    release = threading.Event()
    FakeOutputStream.write_gate = release

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    # Real-time pace: the listener only evaluates checks when frames arrive,
    # like a live microphone — compressed audio would starve them.
    for _ in range(30):  # ~2.4 s — spans at least two STT check intervals
        capture.feed(SPEECH)
        time.sleep(0.08)
    time.sleep(0.3)

    assert played.is_set()
    assert not channel._speak_abort.is_set()
    assert stt.calls >= 2  # the barge-in STT really ran

    release.set()
    channel.disconnect()


def test_barge_phrase_match_normalizes_transcript(monkeypatch):
    channel, *_ = _make_channel(monkeypatch, barge_in_phrase="ok stop")

    assert channel._barge_phrase_match("OK, stop.")
    assert channel._barge_phrase_match("okay stop")
    assert channel._barge_phrase_match("well, ok stop please")
    assert channel._barge_phrase_match("Ok... stop!")
    assert not channel._barge_phrase_match("book report")
    assert not channel._barge_phrase_match("stop")
    assert not channel._barge_phrase_match("ok google stop")
    assert not channel._barge_phrase_match("")


def test_barge_phrase_match_multiple_phrases(monkeypatch):
    """A list of triggers fires on any of them — each still whole-word."""
    channel, *_ = _make_channel(monkeypatch, barge_in_phrase=["ok stop", "attends"])

    assert channel._barge_phrase_match("ok stop")
    assert channel._barge_phrase_match("Attends, s'il te plaît")
    assert channel._barge_phrase_match("well, ok stop please")
    assert not channel._barge_phrase_match("stop")
    assert not channel._barge_phrase_match("attend")  # word boundary
    assert not channel._barge_phrase_match("")


# ---------------------------------------------------------------------------
# Barge burst gate: the user's voice must stand out from the TTS bleed
# ---------------------------------------------------------------------------


def _gate_frames(gate, level: int, count: int, start: float, step: float = 0.08):
    """Feed ``count`` constant-level frames; return (flags, next_timestamp)."""
    flags = []
    now = start
    for _ in range(count):
        flags.append(gate.feed(_frame(level), now))
        now += step
    return flags, now


def test_barge_burst_gate_fires_once_after_burst_ends():
    gate = _BargeBurstGate()
    now = 1_800_000_000.0
    _, now = _gate_frames(gate, 400, 10, now)  # baseline seed (bleed level)
    _, now = _gate_frames(gate, 400, 20, now)  # steady bleed never fires
    flags, now = _gate_frames(gate, 3000, 6, now)  # ~0.5 s of user speech
    tail, _ = _gate_frames(gate, 400, 10, now)
    flags += tail

    assert flags.count(True) == 1
    # The fire lands ~_BARGE_BURST_QUIET_SECONDS after the last loud frame:
    # loud frames end at offset 0.40 s, bleed resumes at 0.48 s and the first
    # frame past 0.30 s of quiet is index 9 of the combined run.
    assert flags.index(True) == 9


def test_barge_burst_gate_ignores_steady_bleed():
    gate = _BargeBurstGate()
    now = 1_800_000_000.0
    _, now = _gate_frames(gate, 400, 10, now)
    flags, _ = _gate_frames(gate, 400, 80, now)  # ~6.4 s of pure bleed
    assert not any(flags)


def test_barge_burst_gate_ignores_single_frame_blips():
    gate = _BargeBurstGate()
    now = 1_800_000_000.0
    _, now = _gate_frames(gate, 400, 10, now)
    flags = []
    for _ in range(8):
        flags += _gate_frames(gate, 3000, 1, now)[0]
        flags += _gate_frames(gate, 400, 6, now + 0.08)[0]
        now += 7 * 0.08  # next blip lands > QUIET_SECONDS after the previous
    assert not any(flags)


def test_barge_burst_gate_fires_mid_burst_past_max():
    gate = _BargeBurstGate()
    now = 1_800_000_000.0
    _, now = _gate_frames(gate, 400, 10, now)
    flags, _ = _gate_frames(gate, 3000, 45, now)  # ~3.6 s continuous speech

    assert flags.count(True) == 1
    # MAX_SECONDS = 2.5: frame k fires when k * 0.08 >= 2.5, i.e. k = 32.
    assert flags.index(True) == 32


def test_barge_burst_gate_baseline_tracks_bleed_changes():
    """A permanent level shift re-baselines on non-loud frames instead of
    firing bursts forever."""
    gate = _BargeBurstGate()
    now = 1_800_000_000.0
    _, now = _gate_frames(gate, 400, 10, now)
    # Bleed jumps to 800 — still under the old threshold (max(720, 1000)),
    # so the EMA adapts upward without a single loud frame.
    _, now = _gate_frames(gate, 800, 80, now)
    # 1200 sits between the old and new thresholds — must stay non-loud.
    flags, _ = _gate_frames(gate, 1200, 30, now)
    assert not any(flags)


def test_barge_in_phrase_burst_check_interrupts_reply(monkeypatch):
    """The burst gate fires an STT check right after the user stops talking —
    proven by disabling the fixed interval, which then cannot catch anything."""
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 60.0)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="ok stop",
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)  # let the listener drain to live audio

    # amp 400 = TTS bleed (seeds the baseline), amp 3000 = the user's voice.
    # Synthetic timestamps keep the gate timing deterministic.
    base = time.time()
    i = 0
    for amp, count in ((400, 15), (3000, 6), (400, 12)):
        for _ in range(count):
            capture.feed(_frame(amp), ts=base + i * 0.08)
            i += 1

    _wait_for_listening(channel)
    channel.disconnect()

    assert played.is_set()
    assert channel.voice_state == VoiceState.LISTENING
    assert tts.synthesized[-1] in _BARGE_ACK_PHRASES
    assert stt.calls >= 2  # utterance + the burst-triggered barge-in check


def test_barge_in_phrase_steady_bleed_never_checks(monkeypatch):
    """Pure TTS-bleed levels must not fire the burst gate: with the periodic
    interval disabled, no barge-in STT call may happen at all."""
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 60.0)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="ok stop",
    )
    release = threading.Event()
    FakeOutputStream.write_gate = release

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    base = time.time()
    for i in range(40):  # ~3.2 s of constant bleed — seeds, then stays flat
        capture.feed(_frame(400), ts=base + i * 0.08)
    time.sleep(0.5)  # let the listener drain the queue

    assert played.is_set()
    assert not channel._speak_abort.is_set()
    assert stt.calls == 1  # only the utterance transcription ran

    release.set()
    channel.disconnect()


def test_barge_in_phrase_idle_cadence_still_checks(monkeypatch):
    """Pure bleed without burst activity drops to the slow idle interval —
    but it must still fire: it is the safety net for speech the burst gate
    cannot see (e.g. the user already talking when the baseline seeded)."""
    # Constant-level audio never forms a burst, so only the idle cadence
    # can produce a check — disable the fast interval to isolate it.
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 60.0)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="rien à signaler",
    )
    release = threading.Event()
    FakeOutputStream.write_gate = release

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être parlée tout ce temps.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    # Real-time pace like a live mic: the listener keeps up and wall-clock
    # cadence actually elapses between frames.
    for _ in range(20):  # ~1.6 s — past the baseline seed, into idle checks
        capture.feed(SPEECH)
        time.sleep(0.08)
    time.sleep(0.3)

    assert played.is_set()
    assert not channel._speak_abort.is_set()  # transcript had no phrase
    assert stt.calls >= 2  # utterance + at least one idle-cadence check

    release.set()
    channel.disconnect()


def test_request_interrupt_only_sets_flag_and_timestamp(monkeypatch):
    """Barge-in must only set the flag: aborting a PortAudio stream from the
    listener thread while the voice thread sits in a blocking ``write()``
    can hang or crash the process. Playback loops abort their own stream."""
    channel, *_ = _make_channel(monkeypatch)
    before = time.time()

    channel._request_interrupt()

    assert channel._speak_abort.is_set()
    assert channel._interrupted_at >= before
    assert not hasattr(channel, "_active_output")


def test_request_interrupt_without_stream_sets_flag_and_timestamp(monkeypatch):
    channel, *_ = _make_channel(monkeypatch)
    before = time.time()

    channel._request_interrupt()

    assert channel._speak_abort.is_set()
    assert channel._interrupted_at >= before
    assert not hasattr(channel, "_active_output")


def test_speak_stream_aborts_mid_playback(monkeypatch):
    import numpy as np

    _fake_sounddevice(monkeypatch)
    channel, _, _, _, _ = _make_channel(monkeypatch)
    tts = FakeStreamingTTS()
    channel._tts_backend = tts

    audible_writes = []

    def write(self, pcm):
        self.writes.append(pcm)
        if np.asarray(pcm).any():
            audible_writes.append(pcm)
            if len(audible_writes) == 1:
                channel._speak_abort.set()

    monkeypatch.setattr(FakeOutputStream, "write", write)

    channel._speak(
        "Une phrase assez longue pour être parlée. "
        "Une deuxième phrase également assez longue pour compter."
    )

    stream = FakeOutputStream.instances[0]
    assert len(audible_writes) == 1  # playback stopped after the first audio chunk
    assert stream.aborted
    # The stream is kept negotiated after a barge-in — the next reply
    # restarts it instead of paying a fresh open + prime.
    assert not stream.closed
    assert stream.stopped
    assert len(FakeOutputStream.instances) == 1  # second sentence never opened
    # The producer may synthesize ahead of the abort — playback is what
    # the flag actually stops.
    assert len(tts.streamed) >= 1

    # A following _speak restarts the same stream object — no reopen.
    channel._speak_abort.clear()
    channel._speak("Une autre phrase pour vérifier la reprise audio.")
    assert len(FakeOutputStream.instances) == 1
    assert not FakeOutputStream.instances[0].closed
    assert not FakeOutputStream.instances[0].stopped


def test_play_wav_honors_abort_event(monkeypatch):
    """play_wav's interruptible path must stop writing once the event is set."""
    import sys
    import threading
    from types import SimpleNamespace

    import openjarvis.speech.voice_io as voice_io

    FakeOutputStream.instances = []
    FakeOutputStream.played_event = None
    FakeOutputStream.write_gate = None
    FakeOutputStream._gate_used = False
    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(OutputStream=FakeOutputStream)
    )

    abort = threading.Event()
    writes = []

    def write(self, pcm):
        writes.append(pcm)
        if len(writes) == 1:
            abort.set()

    monkeypatch.setattr(FakeOutputStream, "write", write)

    # Not a valid WAV → raw int16 PCM fallback; 20000 samples > one 0.1 s
    # chunk at 24 kHz, so a second chunk would be written without the abort.
    voice_io.play_wav(b"\x01\x00" * 20000, sample_rate=24000, abort_event=abort)

    stream = FakeOutputStream.instances[0]
    assert len(writes) == 1
    assert stream.closed


def test_warmup_preloads_stt_and_tts_after_connect(monkeypatch):
    """The idle warmup must probe both backends' health in the background."""
    channel, _, stt, tts, _ = _make_channel(monkeypatch)
    stt_warmed = threading.Event()
    tts_warmed = threading.Event()
    stt.health = Mock(side_effect=lambda: stt_warmed.set() or True)
    tts.health = Mock(side_effect=lambda: tts_warmed.set() or True)

    channel.connect()
    try:
        assert stt_warmed.wait(timeout=5), "STT backend never warmed up"
        assert tts_warmed.wait(timeout=5), "TTS backend never warmed up"
    finally:
        channel.disconnect()


def test_warmup_failure_does_not_affect_listening(monkeypatch):
    """A failing warmup must be swallowed — lazy loading retries later."""
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    stt.health = Mock(side_effect=RuntimeError("boom"))
    tts.health = Mock(side_effect=RuntimeError("boom"))
    handled = threading.Event()

    def handler(cm):
        handled.set()
        channel.send(cm.conversation_id, "Il est midi.", conversation_id=cm.message_id)

    channel.on_message(handler)
    channel.connect()
    assert channel.status() == ChannelStatus.CONNECTED

    _scripted_turn(capture)

    assert handled.wait(timeout=5), "turn broken by a warmup failure"
    assert played.wait(timeout=5)
    channel.disconnect()


def test_llm_warmup_runs_on_connect(monkeypatch):
    """connect() must kick off the LLM preload in the background."""
    channel, _, _, _, _ = _make_channel(monkeypatch)
    warmed = threading.Event()
    warm_mock = Mock(side_effect=lambda config, keep_alive: warmed.set() or None)
    monkeypatch.setattr("openjarvis.engine.preload.warm_configured_llm", warm_mock)

    channel.connect()
    try:
        assert warmed.wait(timeout=5), "LLM warmup never ran"
    finally:
        channel.disconnect()


def test_sentence_pause_scales_with_punctuation(monkeypatch):
    channel, *_ = _make_channel(monkeypatch, sentence_pause_ms=300)
    assert channel._sentence_pause_seconds("First statement.") == pytest.approx(0.3)
    assert channel._sentence_pause_seconds("Really?") == pytest.approx(0.6)
    assert channel._sentence_pause_seconds("Trailing thought…") == pytest.approx(0.6)
    assert channel._sentence_pause_seconds("No punctuation") == pytest.approx(0.3)


def test_sentence_pause_disabled_by_default(monkeypatch):
    channel, *_ = _make_channel(monkeypatch)
    assert channel._sentence_pause_seconds("Really?") == 0.0


def test_speak_waits_pause_between_sentences(monkeypatch):
    """sentence_pause_ms must insert real dead air between spoken chunks."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, sentence_pause_ms=300
    )
    pauses = []
    orig_silence = channel._speech_out.silence

    def spy_silence(seconds, abort_event=None):
        pauses.append(seconds)
        return orig_silence(seconds, abort_event)

    channel._speech_out.silence = spy_silence
    handled = threading.Event()

    def handler(cm):
        handled.set()
        channel.send(
            cm.conversation_id,
            "First sentence is here. Second sentence follows it.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    assert handled.wait(timeout=5)
    # The inter-sentence pause step must actually have played — disconnecting
    # earlier would cut it short.
    deadline = time.time() + 5
    while not pauses and time.time() < deadline:
        time.sleep(0.02)
    channel.disconnect()

    assert any(abs(p - 0.3) < 1e-6 for p in pauses)


def test_llm_warmup_disabled_by_config(monkeypatch):
    channel, _, _, _, _ = _make_channel(monkeypatch, llm_warm=False)
    warm_mock = Mock()
    monkeypatch.setattr("openjarvis.engine.preload.warm_configured_llm", warm_mock)

    channel.connect()
    assert channel.status() == ChannelStatus.CONNECTED
    import time

    time.sleep(0.3)
    channel.disconnect()
    warm_mock.assert_not_called()


def test_llm_warmup_refreshes_until_stopped(monkeypatch):
    """The keep-alive loop re-warms until the channel disconnects."""
    channel, _, _, _, _ = _make_channel(monkeypatch)
    calls = []

    def fake_warm(config, keep_alive):
        calls.append(keep_alive)
        return "qwen3.5:9b"

    monkeypatch.setattr("openjarvis.engine.preload.warm_configured_llm", fake_warm)
    # Shrink the refresh wait: fake the stop event so the first wait returns
    # immediately (not stopped) and the second one ends the loop.
    waits = []

    class FakeEvent:
        def wait(self, timeout):
            waits.append(timeout)
            return len(waits) > 1  # first pass: keep looping, then stop

        def is_set(self):
            return False

    channel._stop_event = FakeEvent()
    channel._warm_llm_loop()

    assert len(calls) == 2  # initial warm + one refresh before the stop
    assert all(value == "30m" for value in calls)


def test_llm_warmup_negative_keep_alive_skips_refresh(monkeypatch):
    """keep_alive=-1 means Ollama never unloads: one warm, no loop."""
    channel, _, _, _, _ = _make_channel(monkeypatch, llm_keep_alive="-1")
    calls = []

    def fake_warm(config, keep_alive):
        calls.append(keep_alive)
        return "qwen3.5:9b"

    monkeypatch.setattr("openjarvis.engine.preload.warm_configured_llm", fake_warm)

    class NeverEvent:
        def wait(self, timeout):
            raise AssertionError("refresh loop should never wait")

        def is_set(self):
            return False

    channel._stop_event = NeverEvent()
    channel._warm_llm_loop()
    assert calls == ["-1"]


# ---------------------------------------------------------------------------
# Progressive (streamed) speech
# ---------------------------------------------------------------------------


def test_send_skips_audio_when_reply_was_streamed(monkeypatch):
    """metadata.streamed_audio tells send() the sentences already played."""
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    channel.connect()
    try:
        ok = channel.send(
            "voice",
            "The full reply text.",
            conversation_id="m1",
            metadata={"streamed_audio": True},
        )
        assert ok is True
        time.sleep(0.1)
        assert tts.synthesized == []
        assert not played.is_set()
    finally:
        channel.disconnect()


def test_send_still_speaks_without_stream_flag(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    channel.connect()
    try:
        ok = channel.send(
            "voice",
            "Blocking reply.",
            conversation_id="m1",
            metadata={"streamed_audio": False},
        )
        assert ok is True
        assert played.wait(timeout=5)
        assert any("Blocking" in s for s in tts.synthesized)
    finally:
        channel.disconnect()


def test_stream_sentence_spoken_and_send_does_not_repeat(monkeypatch):
    """End-to-end turn: handler streams sentences via sentence_callback,
    then send() with streamed_audio must not re-speak the reply."""
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    handled = threading.Event()

    def handler(cm):
        cb = channel.sentence_callback
        assert cb is not None, "sentence_callback must be armed during a turn"
        cb("First part of the answer.")
        cb("Second part of the answer.")
        handled.set()
        channel.send(
            cm.conversation_id,
            "First part of the answer. Second part of the answer.",
            conversation_id=cm.message_id,
            metadata={"streamed_audio": True},
        )

    channel.on_message(handler)
    channel.connect()
    try:
        _scripted_turn(capture)
        assert handled.wait(timeout=5)
        deadline = time.time() + 5
        while len(tts.synthesized) < 2 and time.time() < deadline:
            time.sleep(0.02)
        # Exactly the two streamed sentences — the full reply was not repeated.
        # Synthesis order may interleave with playback (lookahead prefetch),
        # so compare as a set; playback order is what the FIFO queue guarantees.
        assert sorted(tts.synthesized) == sorted(
            [
                "First part of the answer.",
                "Second part of the answer.",
            ]
        )
        deadline = time.time() + 5
        while channel.sentence_callback is not None and time.time() < deadline:
            time.sleep(0.02)
        assert channel.sentence_callback is None
    finally:
        channel.disconnect()


def test_speak_stream_sentence_returns_false_on_abort(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    try:
        assert channel._speak_stream_sentence("Hello there.") is True
        deadline = time.time() + 5
        while not any("Hello" in s for s in tts.synthesized) and time.time() < deadline:
            time.sleep(0.02)
        assert any("Hello" in s for s in tts.synthesized)
        assert channel.voice_state == VoiceState.SPEAKING

        channel._speak_abort.set()
        channel._speech_reset()
        assert channel._speak_stream_sentence("More text.") is False
        deadline = time.time() + 2
        while time.time() < deadline:
            time.sleep(0.02)
        assert not any("More text" in s for s in tts.synthesized)
    finally:
        channel.disconnect()


# ---------------------------------------------------------------------------
# Spoken tool confirmation (confirm_callback)
# ---------------------------------------------------------------------------


def _feed_answer(capture: FakeCapture, speech: bool = True) -> None:
    """Queue a yes/no-shaped utterance with timestamps past the input gate."""
    future = time.time() + 1.0
    frame = SPEECH if speech else SILENCE
    for _ in range(3):
        capture.feed(frame, ts=future)
    for _ in range(3):
        capture.feed(SILENCE, ts=future)


def test_confirm_callback_approves_on_yes(monkeypatch):
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch, stt_text="yes", confirm_timeout_seconds=2.0
    )
    try:
        _feed_answer(capture)
        assert channel.confirm_callback("Allow execution of tool 'x'?") is True
        assert any("Allow execution" in s for s in tts.synthesized)
    finally:
        channel.disconnect()


def test_confirm_callback_refuses_on_no(monkeypatch):
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch, stt_text="no", confirm_timeout_seconds=2.0
    )
    try:
        _feed_answer(capture)
        assert channel.confirm_callback("Allow execution of tool 'x'?") is False
    finally:
        channel.disconnect()


def test_confirm_callback_refuses_on_ambiguous(monkeypatch):
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch, stt_text="what time is it", confirm_timeout_seconds=2.0
    )
    try:
        _feed_answer(capture)
        assert channel.confirm_callback("Allow execution of tool 'x'?") is False
    finally:
        channel.disconnect()


def test_confirm_callback_refuses_on_silence(monkeypatch):
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch, stt_text="yes", confirm_timeout_seconds=0.4
    )
    try:
        # Only gated/silent audio — nothing above the VAD threshold arrives.
        future = time.time() + 1.0
        for _ in range(10):
            capture.feed(SILENCE, ts=future)
        assert channel.confirm_callback("Allow execution of tool 'x'?") is False
    finally:
        channel.disconnect()


def test_confirm_callback_refusal_wins_over_affirmative(monkeypatch):
    channel, capture, stt, tts, _ = _make_channel(
        monkeypatch, stt_text="no, don't do it", confirm_timeout_seconds=2.0
    )
    try:
        _feed_answer(capture)
        assert channel.confirm_callback("Allow execution of tool 'x'?") is False
    finally:
        channel.disconnect()


# ---------------------------------------------------------------------------
# Speech pipeline: queued playback, lookahead prefetch, barge-in reset
# ---------------------------------------------------------------------------


def test_barge_in_ack_gates_its_own_tail(monkeypatch):
    """After a barge-in the input gate must cover the ack's acoustic tail.

    The ack plays *after* ``_interrupted_at`` — anchoring the gate there
    (the old behaviour) left the ack ungated, so Parakeet could transcribe
    "Yes, sir?" into the follow-up utterance: Hydro answering itself.
    """
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0
    )
    _blocking_reply_play(monkeypatch, channel, played)

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Réponse assez longue pour être coupée net.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    capture.feed(WAKE)

    _wait_for_listening(channel)
    gate_remaining = channel._input_gate_until - time.time()
    gate_vs_interrupt = channel._input_gate_until - channel._interrupted_at
    channel.disconnect()

    assert tts.synthesized[-1] in _BARGE_ACK_PHRASES
    # ~post_playback_gate_seconds (0.4) still running just after LISTENING
    # opens — impossible under the old _interrupted_at + 0.15 s anchor.
    assert gate_remaining > 0.2
    assert gate_vs_interrupt > 0.3


def test_speech_reset_drops_queued_items(monkeypatch):
    """A barge-in releases queued sentences and zeroes the inflight count."""
    channel, *_ = _make_channel(monkeypatch)
    try:
        item1 = channel._enqueue_speech("First queued sentence.", trail_pause=True)
        item2 = channel._enqueue_speech("Second queued sentence.", trail_pause=True)
        assert channel._speech_inflight == 2

        channel._speech_reset()

        deadline = time.time() + 5
        while (
            not (item1["done"].is_set() and item2["done"].is_set())
            and time.time() < deadline
        ):
            time.sleep(0.02)
        assert item1["done"].is_set()
        assert item2["done"].is_set()

        deadline = time.time() + 5
        while channel._speech_inflight != 0 and time.time() < deadline:
            time.sleep(0.02)
        assert channel._speech_inflight == 0
    finally:
        channel.disconnect()


def test_speech_pipeline_plays_queued_sentences(monkeypatch):
    """_speak_stream_sentence only enqueues — the worker plays FIFO."""
    channel, capture, stt, tts, played = _make_channel(monkeypatch)
    try:
        assert channel._speak_stream_sentence("Premier message vocal.") is True
        assert channel._speak_stream_sentence("Deuxième message vocal.") is True
        channel._wait_speech_idle()

        assert played.is_set()
        assert sorted(tts.synthesized) == sorted(
            ["Premier message vocal.", "Deuxième message vocal."]
        )
        assert channel._speech_inflight == 0
    finally:
        channel.disconnect()


def test_item_audio_steps_emit_pause_markers(monkeypatch):
    """Live playback and prefetch share one step generator: audio chunks
    interleaved with punctuation-scaled pause markers."""
    channel, *_ = _make_channel(monkeypatch, sentence_pause_ms=100)
    try:
        item = {
            "seq": 0,
            "epoch": channel._speech_epoch,
            "text": (
                "First sentence is long enough to speak. "
                "Second sentence is also long enough to speak?"
            ),
            "trail_pause": True,
            "done": threading.Event(),
            "error": None,
        }
        steps = list(channel._item_audio_steps(item))
        kinds = [step[0] for step in steps]
        # audio, inter-chunk pause, audio, trailing pause ("?" → double).
        assert kinds == ["audio", "pause", "audio", "pause"]
        pauses = [step[1] for step in steps if step[0] == "pause"]
        assert pauses[0] == pytest.approx(0.1)  # "." → base pause
        assert pauses[1] == pytest.approx(0.2)  # "?" → double pause
        for step in steps:
            if step[0] == "audio":
                assert step[1] == 24000
                assert step[2].size > 0
    finally:
        channel.disconnect()


def test_item_audio_steps_split_oversized_without_mid_sentence_pause(monkeypatch):
    """A single over-budget sentence is split for the TTS token cap, but
    its pieces play back-to-back — pauses only land on real sentence
    boundaries."""
    channel, _, _, tts, _ = _make_channel(monkeypatch, sentence_pause_ms=300)
    try:
        # ~240 chars without sentence punctuation → one split_for_speech
        # chunk over the 200-char default cap → two synthesize calls.
        item = {
            "seq": 0,
            "epoch": channel._speech_epoch,
            "text": "mot " * 60,
            "done": threading.Event(),
            "error": None,
        }
        steps = list(channel._item_audio_steps(item))
        kinds = [step[0] for step in steps]
        assert len(tts.synthesized) == 2
        assert all(len(t) <= 200 for t in tts.synthesized)
        assert "pause" not in kinds

        # Two over-budget sentences → pieces stay grouped per sentence and
        # exactly one pause lands between them, never inside one.
        tts.synthesized.clear()
        item["text"] = (
            "Première phrase " + "longue " * 30 + ". "
            "Deuxième phrase " + "aussi longue " * 30 + "."
        )
        steps = list(channel._item_audio_steps(item))
        kinds = [step[0] for step in steps]
        assert len(tts.synthesized) == 5  # 2 pieces + 3 pieces
        assert kinds.count("pause") == 1
    finally:
        channel.disconnect()


def test_speak_raises_when_tts_fails(monkeypatch):
    """A synthesis failure surfaces through _speak like the old path."""
    channel, *_ = _make_channel(monkeypatch)

    class FailingTTS(FakeTTS):
        def synthesize(self, text, **kwargs):
            raise RuntimeError("tts exploded")

    channel._tts_backend = FailingTTS()
    try:
        with pytest.raises(RuntimeError, match="tts exploded"):
            channel._speak("This synthesis will fail.")
    finally:
        channel.disconnect()


def test_enqueue_after_disconnect_never_hangs(monkeypatch):
    """Post-disconnect speak requests resolve immediately instead of
    queueing onto a worker that no longer runs."""
    channel, *_ = _make_channel(monkeypatch)
    channel.disconnect()
    item = channel._enqueue_speech("Too late.")
    assert item["done"].is_set()
    assert item["error"] == "channel stopped"


# ---------------------------------------------------------------------------
# Self-echo suppression: the assistant must not act on its own voice
# ---------------------------------------------------------------------------


def test_echo_suppressed_matches_now_playing_and_recent(monkeypatch):
    """A trigger phrase is echo while its words are on the speakers or in
    the recency window — and plain user speech once memory expires."""
    channel, *_ = _make_channel(monkeypatch, exit_phrase="hydro out")
    try:
        assert not channel._echo_suppressed("hydro out")  # nothing spoken yet

        channel._record_spoken_start("You can say hydro out to exit.")
        assert channel._echo_suppressed("hydro out")
        assert not channel._echo_suppressed("ok stop")  # absent from speech

        channel._record_spoken_end("You can say hydro out to exit.")
        assert channel._spoken_now is None
        assert channel._echo_suppressed("hydro out")  # recency window

        # Expired memory — playback ended long ago: the user is free to
        # repeat the trigger.
        with channel._spoken_lock:
            norm, _ = channel._spoken_recent[-1]
            channel._spoken_recent[-1] = (norm, time.time() - 30)
        assert not channel._echo_suppressed("hydro out")
    finally:
        channel.disconnect()


def test_echo_suppression_disabled_by_config(monkeypatch):
    channel, *_ = _make_channel(
        monkeypatch, exit_phrase="hydro out", self_echo_suppression=False
    )
    try:
        channel._record_spoken_start("Say hydro out to exit.")
        assert not channel._echo_suppressed("hydro out")
    finally:
        channel.disconnect()


def test_is_echo_utterance_requires_contiguous_span(monkeypatch):
    channel, *_ = _make_channel(monkeypatch)
    try:
        channel._record_spoken_end("You can say hydro out to exit the session.")
        assert channel._is_echo_utterance("say hydro out to exit")
        assert channel._is_echo_utterance(
            "You can say hydro out to exit the session"
        )
        # Same words shuffled are not contiguous — never treated as echo.
        assert not channel._is_echo_utterance("you can hydro exit say")
        # Novel content is the user, never echo.
        assert not channel._is_echo_utterance("what time is it now")
        # Too short to judge — yes/no answers are legitimate turns.
        assert not channel._is_echo_utterance("hydro out")
    finally:
        channel.disconnect()


def test_exit_phrase_echo_during_playback_is_suppressed(monkeypatch):
    """The reply itself mentions the exit phrase: the TTS bleed transcribes
    back into an exact trigger match, but the channel must stay up — the
    assistant is reading its own words, not hearing the user."""
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=0.0,
        barge_in_phrase="ok stop",
        exit_phrase="echo out",
        exit_reply="Goodbye, sir.",
        stt_text="hello",
    )
    release = threading.Event()

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "You can say echo out whenever you want me to stop, sir.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)  # transcript "hello" → reply starts playing
    assert played.wait(timeout=5)
    FakeOutputStream.write_gate = release  # too late for the first write…
    # …but playback of a multi-chunk reply holds on regardless in speech;
    # what matters here is only that frames are evaluated while the memory
    # covers them — which both now-playing and the recency window provide.

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    stt.text = "echo out"  # the bleed transcribes the trigger verbatim
    for _ in range(20):  # ~1.6 s — spans several STT checks
        capture.feed(SPEECH)
        time.sleep(0.08)

    assert not channel.exit_requested.is_set(), (
        "echo of the assistant's own voice shut the channel down"
    )
    assert not channel._speak_abort.is_set()
    release.set()
    channel.disconnect()
    assert "Goodbye, sir." not in tts.synthesized


def test_barge_phrase_echo_during_playback_is_suppressed(monkeypatch):
    """Same protection for the barge-in trigger: a reply that quotes the
    trigger phrase must not interrupt itself."""
    monkeypatch.setattr(
        "openjarvis.channels.voice._BARGE_STT_IDLE_INTERVAL_SECONDS", 0.3
    )
    monkeypatch.setattr("openjarvis.channels.voice._BARGE_STT_INTERVAL_SECONDS", 0.3)
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=0.0,
        barge_in_phrase="ok stop",
        stt_text="hello",
    )

    def handler(cm):
        channel.send(
            cm.conversation_id,
            "Just say ok stop whenever you want to cut me off, sir.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)
    assert played.wait(timeout=5)

    _wait_for_barge_listener(channel)
    time.sleep(0.05)
    stt.text = "ok stop"  # echo of the reply quoting the trigger
    for _ in range(20):
        capture.feed(SPEECH)
        time.sleep(0.08)

    assert not channel._speak_abort.is_set(), (
        "echo of the assistant quoting the trigger interrupted the reply"
    )
    channel.disconnect()


def test_echo_tail_phantom_turn_is_dropped(monkeypatch):
    """The echo tail of a reply can open a phantom turn after playback
    ends. The transcript is entirely the assistant's own recent speech:
    it must be dropped before dispatch — and never reach the exit matcher
    even though it contains the trigger."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        stt_text="hello",
        exit_phrase="echo out",
        always_listening=True,
        follow_up_seconds=0.0,
    )
    received = []

    def handler(cm):
        received.append(cm)
        channel.send(
            cm.conversation_id,
            "You can say echo out whenever you want me to stop, sir.",
            conversation_id=cm.message_id,
        )

    channel.on_message(handler)
    channel.connect()
    _scripted_turn(capture)  # first turn: "hello" → reply plays
    assert played.wait(timeout=5)

    # Wait for playback to fully end and the channel to idle again.
    deadline = time.time() + 5
    while channel.voice_state != VoiceState.IDLE and time.time() < deadline:
        time.sleep(0.02)
    assert channel.voice_state == VoiceState.IDLE
    time.sleep(0.5)  # past the post-playback input gate

    # The echo tail is heard as a fresh utterance — verbatim slice of what
    # was just spoken, trigger included.
    stt.text = "you can say echo out whenever you want"
    calls_before = stt.calls
    for _ in range(8):  # ~0.6 s of sustained speech opens the turn
        capture.feed(SPEECH)
    for _ in range(4):  # silence ends it → PROCESSING
        capture.feed(SILENCE)

    deadline = time.time() + 5
    while stt.calls == calls_before and time.time() < deadline:
        time.sleep(0.02)
    assert stt.calls > calls_before, "the echo turn was never transcribed"
    time.sleep(0.3)  # let the dispatch decision settle

    assert len(received) == 1, "Hydro dispatched its own echo to the agent"
    assert not channel.exit_requested.is_set()
    channel.disconnect()


def test_ui_snapshot_meters_and_captions(monkeypatch):
    import numpy as np

    channel, _, _, _, _ = _make_channel(monkeypatch)
    channel._feed_listening(SPEECH)
    assert channel.ui_snapshot()["input_level"] == 0.25
    channel._feed_listening(SILENCE)
    assert channel.ui_snapshot()["input_level"] == 0.0
    channel._set_state(VoiceState.SPEAKING)
    levels = []
    monkeypatch.setattr(
        channel._speech_out,
        "write",
        lambda *_args: levels.append(channel.ui_snapshot()["output_level"]),
    )
    channel._write_pcm({"epoch": channel._speech_epoch}, 16000, np.ones(1600) * 0.125)
    assert levels == [0.5]
    channel._set_state(VoiceState.IDLE)
    assert channel.ui_snapshot()["output_level"] == 0

    monkeypatch.setattr(channel, "_transcribe", lambda _frames: "Hydro bonjour")
    monkeypatch.setattr(channel, "_after_turn", lambda: None)
    channel._handle_utterance([SPEECH])
    assert channel.ui_snapshot()["last_user_text"] == "bonjour"

    channel._status = ChannelStatus.CONNECTED
    monkeypatch.setattr(channel, "_start_barge_listener", lambda: None)
    monkeypatch.setattr(channel, "_speak", lambda _text: None)
    assert channel.send("voice", "Hello")
    assert channel.ui_snapshot()["last_assistant_text"] == "Hello"


def test_debug_transcript_survives_turns_and_is_bounded(monkeypatch):
    channel, _, _, _, _ = _make_channel(monkeypatch)
    monkeypatch.setattr(channel, "_after_turn", lambda: None)
    monkeypatch.setattr(channel, "_transcribe", lambda _frames: "Hydro bonjour")
    channel._handle_utterance([SPEECH])
    steps = queue.Queue()
    steps.put(_SPEECH_STEPS_END)
    channel._play_item({
        "text": "Bonjour à vous.",
        "steps_q": steps,
        "epoch": channel._speech_epoch,
        "done": threading.Event(),
    })
    stale_steps = queue.Queue()
    stale_steps.put(_SPEECH_STEPS_END)
    channel._play_item({
        "text": "Never heard.",
        "steps_q": stale_steps,
        "epoch": channel._speech_epoch - 1,
        "done": threading.Event(),
    })
    channel._begin_listening(follow_up=True)
    monkeypatch.setattr(channel, "_is_echo_utterance", lambda _text: True)
    channel._handle_utterance([SPEECH])

    transcript = channel.debug_snapshot()["transcript"]
    assert [(e["role"], e["text"]) for e in transcript] == [
        ("user", "bonjour"),
        ("assistant", "Bonjour à vous."),
        ("ignored", "Hydro bonjour"),
    ]
    assert "transcript" not in channel.ui_snapshot()

    for i in range(_TRANSCRIPT_MAX_ENTRIES + 5):
        channel._record_transcript("user", str(i))
    transcript = channel.debug_snapshot()["transcript"]
    assert len(transcript) == _TRANSCRIPT_MAX_ENTRIES
    assert transcript[0]["text"] == "5"


def test_tasks_snapshot_follows_the_voice_turn(monkeypatch):
    from openjarvis.core.events import EventBus, EventType

    bus = EventBus()
    voice_cfg = _voice_config()
    channel = VoiceChannel(
        bus=bus, config=_fake_config(voice_cfg), voice_config=voice_cfg
    )
    monkeypatch.setattr(channel, "_after_turn", lambda: None)
    monkeypatch.setattr(channel, "_transcribe", lambda _frames: "delegate it")
    monkeypatch.setattr(channel, "_ask_confirmation", lambda _prompt: False)
    seen = []

    def handler(_message):
        bus.publish(EventType.TOOL_CALL_START, {"tool": "web_search"})
        bus.publish(EventType.TOOL_CALL_END, {"tool": "web_search", "success": True})
        seen.append(channel.tasks_snapshot()["tasks"][0]["status"])
        assert channel._confirm_tool_call("Sure?") is False

    channel.on_message(handler)
    channel._handle_utterance([SPEECH])
    (task,) = channel.tasks_snapshot()["tasks"]
    assert seen == ["running"]
    assert (task["request"], task["status"]) == ("delegate it", "declined")


def test_connect_respects_other_hydro_lock_but_not_own(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    lock = tmp_path / ".openjarvis" / "hydro.lock"
    lock.parent.mkdir()
    monkeypatch.setattr("openjarvis.cli.hydro_cmd._pid_alive", lambda _pid: True)
    monkeypatch.setattr("openjarvis.cli.hydro_cmd._is_hydro_process", lambda _pid: True)
    channel, _, _, _, _ = _make_channel(monkeypatch)
    lock.write_text(str(os.getpid() + 1))
    channel.connect()
    assert channel.status() == ChannelStatus.ERROR
    lock.write_text(str(os.getpid()))
    channel.connect()
    try:
        assert channel.status() == ChannelStatus.CONNECTED
    finally:
        channel.disconnect()
