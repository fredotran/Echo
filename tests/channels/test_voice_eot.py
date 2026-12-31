"""Tests for semantic end-of-turn detection in the voice channel.

Smart Turn judges pauses semantically: a mid-sentence hesitation keeps the
turn open while a finished answer commits early. These tests drive the
turn state machine with a fake detector — no ONNX runtime, no model
download, deterministic probabilities.
"""

from __future__ import annotations

import threading

from openjarvis.channels._stubs import ChannelStatus

from .test_voice import (
    SILENCE,
    SPEECH,
    WAKE,
    _make_channel,
)


class FakeEOT:
    """Scriptable stand-in for SmartTurnDetector."""

    def __init__(self, probabilities) -> None:
        self.available = True
        self._probabilities = list(probabilities)
        self.calls = 0

    def predict(self, frames) -> float:
        self.calls += 1
        if self._probabilities:
            return self._probabilities.pop(0)
        return 0.0

    def warmup(self) -> bool:
        return True


def _make_eot_channel(monkeypatch, probabilities, **cfg_overrides):
    cfg_overrides.setdefault("eot_enabled", True)
    cfg_overrides.setdefault("eot_mode", "commit")
    cfg_overrides.setdefault("eot_trigger_seconds", 0.3)
    cfg_overrides.setdefault("eot_max_seconds", 0.8)
    cfg_overrides.setdefault("eot_reeval_seconds", 0.3)
    # Large legacy budget: proves the semantic path (not silence_seconds)
    # is what ends or extends the turn.
    cfg_overrides.setdefault("silence_seconds", 30.0)
    channel, capture, stt, tts, played = _make_channel(monkeypatch, **cfg_overrides)
    detector = FakeEOT(probabilities)
    channel._eot = detector
    return channel, capture, stt, detector


def _utterance_with_pause(capture, speech_frames=3, pause_frames=6):
    """One wake + speech, then trailing silence."""
    capture.feed(WAKE)
    for _ in range(speech_frames):
        capture.feed(SPEECH)
    for _ in range(pause_frames):
        capture.feed(SILENCE)


def test_complete_turn_commits_after_confirmed_verdict(monkeypatch):
    """A high probability ends the turn once the verdict persists across
    one re-evaluation — still far below the fixed silence budget."""
    channel, capture, stt, detector = _make_eot_channel(monkeypatch, [0.9, 0.9])
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()
    assert channel.status() == ChannelStatus.CONNECTED

    # Eval 1 at ~0.32s of pause (pending), eval 2 at ~0.64s (confirms) —
    # both far below the deliberately huge fixed budget.
    _utterance_with_pause(capture, pause_frames=8)

    assert handled.wait(timeout=5), "complete turn never committed"
    assert detector.calls == 2
    assert stt.calls == 1
    channel.disconnect()


def test_single_complete_verdict_never_commits(monkeypatch):
    """Speakers pause after clauses that merely sound finished: one flash
    of 'complete' must not cut the turn — only persistence commits."""
    channel, capture, stt, detector = _make_eot_channel(monkeypatch, [0.9])
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # One evaluation, verdict complete — then speech resumes. Without the
    # persistence rule the turn would have been cut at the first pause.
    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(5):
        capture.feed(SILENCE)
    for _ in range(3):
        capture.feed(SPEECH)

    import time

    time.sleep(1.0)
    assert not handled.is_set(), "single unconfirmed verdict cut the turn"
    assert stt.calls == 0
    channel.disconnect()


def test_incomplete_pause_keeps_listening(monkeypatch):
    """Low probability means mid-sentence hesitation: the turn stays open
    and speech that resumes is part of the same utterance."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.1, 0.95, 0.95]
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # First pause: 0.4s — evaluated once, verdict "incomplete".
    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(5):
        capture.feed(SILENCE)
    # Speech resumes — the hesitation — then a second pause the model
    # judges final (twice, per the persistence rule).
    for _ in range(3):
        capture.feed(SPEECH)
    for _ in range(10):
        capture.feed(SILENCE)

    assert handled.wait(timeout=5), "turn never committed after final verdict"
    assert detector.calls == 3
    assert stt.calls == 1  # one single utterance, not two
    channel.disconnect()


def test_hard_cap_ends_turn_when_model_never_completes(monkeypatch):
    """If the model keeps answering 'incomplete', eot_max_seconds still
    closes the turn — nobody waits forever mid-pause."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.1, 0.1, 0.1, 0.1, 0.1]
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # 12 silence frames x 80ms = 0.96s — beyond the 0.8s hard cap.
    _utterance_with_pause(capture, pause_frames=12)

    assert handled.wait(timeout=5), "hard cap never closed the turn"
    assert stt.calls == 1
    channel.disconnect()


def test_inference_failure_falls_back_to_silence_budget(monkeypatch):
    """A broken detector degrades to the historical fixed silence budget
    for the rest of the turn instead of cutting or hanging."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [-1.0], silence_seconds=0.5
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # 7 silence frames x 80ms = 0.56s — past the fallback 0.5s budget but
    # below the 0.8s semantic hard cap.
    _utterance_with_pause(capture, pause_frames=7)

    assert handled.wait(timeout=5), "fallback silence budget never fired"
    channel.disconnect()


def test_disabled_eot_uses_fixed_budget(monkeypatch):
    """eot_enabled=False never consults the detector at all."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.99], eot_enabled=False, silence_seconds=0.5
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    _utterance_with_pause(capture, pause_frames=7)

    assert handled.wait(timeout=5)
    assert detector.calls == 0
    channel.disconnect()


def test_reeval_respects_reeval_interval(monkeypatch):
    """After an 'incomplete' verdict the next evaluation waits for
    eot_reeval_seconds of additional pause rather than every frame."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.1, 0.9, 0.9], eot_max_seconds=2.0
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # First eval at ~0.32s of pause (incomplete) → next eval due at ~0.62s.
    # Eval 2 fires at 0.64s (complete, pending) → eval 3 confirms at ~0.94s.
    _utterance_with_pause(capture, pause_frames=12)

    assert handled.wait(timeout=5)
    assert detector.calls == 3
    channel.disconnect()


def test_no_evaluation_before_speech_starts(monkeypatch):
    """Silence at the very start of a turn (user hasn't spoken yet) never
    reaches the model — the no-speech timeout owns that path."""
    channel, capture, stt, detector = _make_eot_channel(monkeypatch, [0.9])
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    # Wake, then only silence — the startup timeout returns to idle.
    capture.feed(WAKE)
    for _ in range(15):
        capture.feed(SILENCE)

    import time

    time.sleep(1.5)
    assert detector.calls == 0
    assert not handled.is_set()
    channel.disconnect()


def test_hysteresis_band_does_not_count_marginal_frames(monkeypatch):
    """Frames in the hysteresis band (0.6x-1x the silence threshold) are
    trailing syllables, not pauses: they neither reset nor grow the
    silence counter, so quiet speech tails don't inflate the pause."""
    import struct as _struct

    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.9, 0.9], silence_seconds=0.5, eot_enabled=False
    )
    handled = threading.Event()

    def handler(cm):
        handled.set()

    channel.on_message(handler)
    channel.connect()

    marginal = _struct.pack(f"{1280}h", *([350] * 1280))  # 300 < 350 < 500
    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    # A long stretch of marginal frames: without hysteresis these count as
    # silence and the fixed 0.5s budget would close the turn mid-speech.
    for _ in range(12):
        capture.feed(marginal)
    for _ in range(2):
        capture.feed(SPEECH)

    import time

    time.sleep(1.0)
    assert not handled.is_set(), "marginal frames were counted as silence"
    channel.disconnect()


def _drive_silence(capture, frames):
    for _ in range(frames):
        capture.feed(SILENCE)


def test_hold_mode_never_commits_before_budget(monkeypatch):
    """The whole point of hold mode: even a maximally confident 'complete'
    verdict cannot end the turn before the fixed silence budget elapses."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.99, 0.99], silence_seconds=1.0, eot_mode="hold"
    )
    handled = threading.Event()
    channel.on_message(lambda cm: handled.set())
    channel.connect()

    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    # 0.72s of measured pause — under the 1.0s budget despite confident verdicts.
    _drive_silence(capture, 9)

    import time

    time.sleep(0.8)
    assert not handled.is_set()
    assert detector.calls == 0, "the model must not even be evaluated before the budget"
    channel.disconnect()


def test_hold_mode_commits_at_budget_when_complete(monkeypatch):
    """Once the budget elapses, a 'complete' verdict commits the turn —
    matching the latency the fixed budget would have had anyway."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.9], silence_seconds=0.4, eot_mode="hold"
    )
    done = threading.Event()
    channel.on_message(lambda cm: done.set())
    channel.connect()

    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    _drive_silence(capture, 30)

    assert done.wait(2.0)
    assert stt.calls
    channel.disconnect()


def test_hold_mode_extends_incomplete_pause(monkeypatch):
    """A confident 'incomplete' verdict at budget expiry holds the turn open
    so the speaker can resume — the one job the model keeps in hold mode."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.1, 0.9], silence_seconds=0.4, eot_mode="hold"
    )
    turns = []
    done = threading.Event()

    def handler(cm):
        turns.append(cm.content)
        done.set()

    channel.on_message(handler)
    channel.connect()

    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    _drive_silence(capture, 8)  # past the 0.4s budget — first eval: incomplete
    for _ in range(2):
        capture.feed(SPEECH)  # speaker resumes inside the held pause window
    _drive_silence(capture, 30)  # second pause: 'complete' verdict commits

    assert done.wait(2.0)
    assert detector.calls == 2
    channel.disconnect()


def test_hold_mode_max_seconds_caps_extension(monkeypatch):
    """Even an endless stream of 'incomplete' verdicts cannot hold the pause
    past eot_max_seconds."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [0.1, 0.1, 0.1, 0.1], silence_seconds=0.4, eot_mode="hold",
        eot_max_seconds=1.0,
    )
    done = threading.Event()
    channel.on_message(lambda cm: done.set())
    channel.connect()

    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    _drive_silence(capture, 40)

    assert done.wait(2.0)
    channel.disconnect()


def test_hold_mode_inference_failure_commits_after_budget(monkeypatch):
    """If inference breaks once the budget has already elapsed, the turn
    commits — fail closed, never an endless hang."""
    channel, capture, stt, detector = _make_eot_channel(
        monkeypatch, [-1.0], silence_seconds=0.4, eot_mode="hold"
    )
    done = threading.Event()
    channel.on_message(lambda cm: done.set())
    channel.connect()

    capture.feed(WAKE)
    for _ in range(3):
        capture.feed(SPEECH)
    _drive_silence(capture, 30)

    assert done.wait(2.0)
    channel.disconnect()
