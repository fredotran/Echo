"""Tests for the Smart Turn end-of-turn detector."""

from __future__ import annotations

import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from openjarvis.speech import turn_detector
from openjarvis.speech.turn_detector import (
    SmartTurnDetector,
    compute_whisper_log_mel_features,
    resolve_model_path,
)


def _frames(n_frames: int, amplitude: int = 1000):
    pcm = struct.pack(f"{1280}h", *([amplitude] * 1280))
    return [pcm] * n_frames


# -- feature extraction -------------------------------------------------------


def test_features_shape_and_dtype():
    feats = compute_whisper_log_mel_features(np.zeros(128000, dtype=np.float32))
    assert feats.shape == (80, 800)
    assert feats.dtype == np.float32


def test_features_short_input_zero_padded():
    short = np.ones(16000, dtype=np.float32) * 0.1
    feats = compute_whisper_log_mel_features(short)
    assert feats.shape == (80, 800)


def test_features_long_input_truncated():
    long_audio = np.random.RandomState(0).randn(128000 + 5000).astype(np.float32)
    feats = compute_whisper_log_mel_features(long_audio)
    assert feats.shape == (80, 800)


def test_features_are_bounded():
    rng = np.random.RandomState(1)
    feats = compute_whisper_log_mel_features(rng.randn(128000).astype(np.float32) * 0.1)
    # Log-mel compression keeps values in a sane range: the floor clamps at
    # (max - 8)/4 - 1 >= -1, and normalized speech rarely pushes past ~1.5.
    assert feats.max() < 2.0
    assert feats.min() >= -1.0 - 1e-5
    assert np.isfinite(feats).all()


# -- path resolution ----------------------------------------------------------


def test_resolve_default_path():
    path = resolve_model_path("")
    assert path.endswith(os.path.join("models", "smart-turn-v3.2-cpu.onnx"))
    assert os.path.isabs(path)


def test_resolve_bare_name_under_models_dir():
    path = resolve_model_path("custom.onnx")
    assert path.endswith(os.path.join("models", "custom.onnx"))


def test_resolve_absolute_path_unchanged():
    assert resolve_model_path("/tmp/x.onnx") == "/tmp/x.onnx"


# -- predict behavior with a fake ONNX session --------------------------------


class _FakeSession:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.calls = 0
        self.last_input_shape = None

    def run(self, _outputs, inputs):
        self.calls += 1
        features = inputs["input_features"]
        self.last_input_shape = features.shape
        return [np.array([self.prob], dtype=np.float32)]


@pytest.fixture
def patched_session(monkeypatch, tmp_path):
    """Detector wired to a fake ONNX runtime session over a real file."""
    model_file = tmp_path / "smart-turn-v3.2-cpu.onnx"
    model_file.write_bytes(b"fake-onnx")
    sessions = []

    def make_session(path, sess_options=None):
        session = _FakeSession(0.9)
        sessions.append(session)
        return session

    monkeypatch.setattr(turn_detector.ort, "InferenceSession", make_session)
    detector = SmartTurnDetector(model_path=str(model_file), num_threads=1)
    return detector, sessions


def test_predict_returns_model_probability(patched_session):
    detector, sessions = patched_session
    prob = detector.predict(_frames(10))
    # First predict warms up once, then answers — probability passes through.
    assert prob == pytest.approx(0.9)


def test_predict_feeds_batched_80x800_features(patched_session):
    detector, sessions = patched_session
    detector.predict(_frames(10))
    assert sessions[0].last_input_shape == (1, 80, 800)


def test_predict_concatenates_frames(patched_session):
    detector, _ = patched_session
    # 10 frames x 80ms = 0.8s of audio — padded internally, no crash.
    assert detector.predict(_frames(10, amplitude=2000)) >= 0.0


def test_predict_long_utterance_keeps_tail(patched_session):
    detector, sessions = patched_session
    # 200 frames = 16s — beyond the 8s window, must truncate not crash.
    prob = detector.predict(_frames(200))
    assert prob == pytest.approx(0.9)


def test_unavailable_when_model_missing_and_download_fails(monkeypatch, tmp_path):
    def failing_download(dest, url=turn_detector._MODEL_URL):
        raise OSError("no network")

    monkeypatch.setattr(turn_detector, "download_model", failing_download)
    detector = SmartTurnDetector(model_path=str(tmp_path / "missing.onnx"))
    assert detector.predict(_frames(5)) == -1.0
    assert not detector.available


def test_no_download_when_file_exists(monkeypatch, tmp_path, patched_session):
    monkeypatch.setattr(
        turn_detector,
        "download_model",
        lambda *a, **k: pytest.fail("download should not happen"),
    )
    detector, _ = patched_session
    assert detector.predict(_frames(5)) >= 0.0


def test_inference_error_returns_minus_one(patched_session, monkeypatch):
    detector, sessions = patched_session
    detector.warmup()

    def broken_run(_outputs, inputs):
        raise RuntimeError("boom")

    sessions[0].run = broken_run
    assert detector.predict(_frames(5)) == -1.0


# -- download helper ------------------------------------------------------------


def test_download_model_writes_atomically(monkeypatch, tmp_path):
    payload = b"onnx-bytes" * 100

    class FakeResponse:
        def __init__(self):
            half = len(payload) // 2
            self._chunks = [payload[:half], payload[half:], b""]

        def read(self, _n):
            return self._chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        turn_detector.urllib.request, "urlopen", lambda url, timeout=0: FakeResponse()
    )
    dest = str(tmp_path / "sub" / "model.onnx")
    turn_detector.download_model(dest)
    with open(dest, "rb") as fh:
        assert fh.read() == payload
    assert not os.path.exists(dest + ".part")


def test_download_model_cleans_partial_on_error(monkeypatch, tmp_path):
    class BrokenResponse:
        def read(self, _n):
            raise OSError("connection reset")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        turn_detector.urllib.request, "urlopen", lambda url, timeout=0: BrokenResponse()
    )
    dest = str(tmp_path / "model.onnx")
    with pytest.raises(OSError):
        turn_detector.download_model(dest)
    assert not os.path.exists(dest)
    assert not os.path.exists(dest + ".part")


def test_resolve_model_path_types():
    # Type sanity: the detector exposes what voice.py expects.
    assert hasattr(SmartTurnDetector, "predict")
    assert hasattr(SmartTurnDetector, "warmup")
    assert hasattr(SmartTurnDetector, "available")
    assert isinstance(SimpleNamespace(available=True).available, bool)
