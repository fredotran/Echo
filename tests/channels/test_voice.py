"""Tests for the always-on VoiceChannel with fully fake audio backends."""

from __future__ import annotations

import queue
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openjarvis.channels._stubs import ChannelStatus
from openjarvis.channels.voice import (
    VoiceChannel,
    VoiceState,
    _BargeBurstGate,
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
    play_mock = Mock(side_effect=lambda *a, **k: played.set())
    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", play_mock)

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


def test_speakable_text_strips_markup():
    assert speakable_text("**Bonjour** `monde`") == "Bonjour monde"
    assert speakable_text("Vois [ce lien](https://x.y) ici") == "Vois ce lien ici"
    text = speakable_text("Texte\n```python\ndef foo(): pass\n```\nfin")
    assert "def foo" not in text
    assert speakable_text("# Titre\n- item") == "Titre item"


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
        "barge_in_timeout_seconds = 3.5\n"
        'barge_in_phrase = "stop net"\n'
    )
    config = load_config(path=config_file)
    assert config.channel.voice.assistant_name == "Hydro"
    assert config.channel.voice.wake_model_path == "~/hydro.onnx"
    assert config.channel.voice.wake_threshold == pytest.approx(0.7)
    assert config.channel.voice.silence_seconds == pytest.approx(0.9)
    assert config.channel.voice.barge_in is False
    assert config.channel.voice.barge_in_ack == "Oui ?"
    assert config.channel.voice.barge_in_timeout_seconds == pytest.approx(3.5)
    assert config.channel.voice.barge_in_phrase == "stop net"
    assert VoiceChannelConfig().barge_in is True
    assert VoiceChannelConfig().barge_in_ack == "Yes, sir?"
    assert VoiceChannelConfig().barge_in_timeout_seconds == pytest.approx(2.0)
    assert VoiceChannelConfig().barge_in_phrase == ""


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
                yield np.zeros(800, dtype=np.float32)

        return 24000, _chunks()


class FakeOutputStream:
    """sounddevice.OutputStream stand-in capturing written frames."""

    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.writes: list = []
        self.closed = False
        self.aborted = False
        FakeOutputStream.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def write(self, pcm):
        self.writes.append(pcm)

    def abort(self):
        self.aborted = True


def _fake_sounddevice(monkeypatch):
    import sys
    from types import SimpleNamespace

    FakeOutputStream.instances = []
    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(OutputStream=FakeOutputStream)
    )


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
    assert stream.closed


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


def test_speak_falls_back_to_play_wav_without_streaming(monkeypatch):
    channel, _, _, tts, played = _make_channel(monkeypatch)
    # FakeTTS has no synthesize_stream — the classic path must run.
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
    """play_wav mock: the first playback waits for the barge-in, later
    calls (the ack, follow-up replies) return immediately."""
    play_calls = []

    def blocking_play(*args, **kwargs):
        played.set()
        play_calls.append(1)
        if len(play_calls) == 1:
            channel._speak_abort.wait(timeout=5)

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", blocking_play)
    return play_calls


def _wait_for_listening(channel, timeout=5):
    deadline = time.time() + timeout
    while channel.voice_state != VoiceState.LISTENING and time.time() < deadline:
        time.sleep(0.02)
    assert channel.voice_state == VoiceState.LISTENING


def test_barge_in_wake_word_interrupts_reply(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0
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
    # spoken, and the follow-up window is open for the next command.
    assert len(tts.synthesized) == 2
    assert tts.synthesized[-1] == "Yes, sir?"
    assert stt.calls == 1


def test_barge_in_ignores_audio_queued_before_playback(monkeypatch):
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0
    )
    release = threading.Event()

    def gated_play(*args, **kwargs):
        played.set()
        release.wait(timeout=5)

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", gated_play)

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

    def gated_play(*args, **kwargs):
        played.set()
        release.wait(timeout=5)

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", gated_play)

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
    """An empty barge_in_ack cuts playback without the spoken acknowledgement."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch, follow_up_seconds=15.0, barge_in_ack=""
    )
    play_calls = _blocking_reply_play(monkeypatch, channel, played)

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
    assert len(play_calls) == 1
    assert len(tts.synthesized) == 1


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

    # The post-interrupt gate (~0.15 s) would eat an instant reply; in real
    # life the "Yes, sir?" acknowledgement takes about a second anyway.
    time.sleep(0.2)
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
    assert tts.synthesized[-1] == "Yes, sir?"
    assert stt.calls >= 2  # utterance + at least one barge-in check


def test_barge_in_phrase_ignores_unrelated_transcript(monkeypatch):
    """A transcript without the phrase must not cut the reply — proof the
    wake-word model is not consulted at all in phrase mode."""
    channel, capture, stt, tts, played = _make_channel(
        monkeypatch,
        follow_up_seconds=15.0,
        barge_in_phrase="ok stop",
        stt_text="what time is it",
    )
    release = threading.Event()

    def gated_play(*args, **kwargs):
        played.set()
        release.wait(timeout=5)

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", gated_play)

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
    # frame past 0.35 s of quiet is index 10 of the combined run.
    assert flags.index(True) == 10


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
    assert tts.synthesized[-1] == "Yes, sir?"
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

    def gated_play(*args, **kwargs):
        played.set()
        release.wait(timeout=5)

    monkeypatch.setattr("openjarvis.speech.voice_io.play_wav", gated_play)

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
    _fake_sounddevice(monkeypatch)
    channel, _, _, _, _ = _make_channel(monkeypatch)
    tts = FakeStreamingTTS()
    channel._tts_backend = tts

    writes = []

    def write(self, pcm):
        writes.append(pcm)
        if len(writes) == 1:
            channel._speak_abort.set()

    monkeypatch.setattr(FakeOutputStream, "write", write)

    channel._speak(
        "Une phrase assez longue pour être parlée. "
        "Une deuxième phrase également assez longue pour compter."
    )

    stream = FakeOutputStream.instances[0]
    assert len(writes) == 1  # playback stopped after the first audio chunk
    assert stream.aborted
    assert stream.closed
    assert len(FakeOutputStream.instances) == 1  # second sentence never opened
    assert len(tts.streamed) == 1


def test_play_wav_honors_abort_event(monkeypatch):
    """play_wav's interruptible path must stop writing once the event is set."""
    import sys
    import threading
    from types import SimpleNamespace

    import openjarvis.speech.voice_io as voice_io

    FakeOutputStream.instances = []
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
    waits = []
    orig_wait = channel._speak_abort.wait

    def spy_wait(timeout=None):
        waits.append(timeout)
        return orig_wait(timeout)

    channel._speak_abort.wait = spy_wait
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
    # Both chunks must be synthesized for the inter-sentence pause to have
    # already happened — disconnecting earlier would cut the wait short.
    deadline = time.time() + 5
    while len(tts.synthesized) < 2 and time.time() < deadline:
        time.sleep(0.05)
    channel.disconnect()

    pauses = [w for w in waits if w is not None]
    assert any(abs(w - 0.3) < 1e-6 for w in pauses)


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
        assert tts.synthesized == [
            "First part of the answer.",
            "Second part of the answer.",
        ]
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
        assert any("Hello" in s for s in tts.synthesized)
        assert channel.voice_state == VoiceState.SPEAKING

        channel._speak_abort.set()
        assert channel._speak_stream_sentence("More text.") is False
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
