"""Tests for the sherpa-onnx speech backend."""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech import sherpa_onnx as sherpa_module
from openjarvis.speech.sherpa_onnx import SherpaOnnxBackend

pytestmark = pytest.mark.skipif(
    sherpa_module.sherpa_onnx is None or sherpa_module.av is None,
    reason="sherpa-onnx or PyAV not installed",
)

_SAMPLE_RATE = 16000


def _make_wav(seconds: float = 1.0, freq: float = 440.0) -> bytes:
    """Real 16 kHz mono WAV bytes (sine) so PyAV decode runs for real."""
    import io

    import soundfile as sf

    t = np.arange(int(seconds * _SAMPLE_RATE)) / _SAMPLE_RATE
    audio = (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, _SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_model_dir(tmp_path) -> str:
    """Create the empty model files the backend looks for."""
    model_dir = tmp_path / "parakeet-test"
    model_dir.mkdir()
    for name in (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
    ):
        (model_dir / name).write_bytes(b"stub")
    return str(model_dir)


def _mock_recognizer(texts=(" hello world",), lang="en"):
    """Recognizer whose decode_stream yields canned results per call."""
    recognizer = MagicMock()
    streams = []
    for text in texts:
        stream = MagicMock()
        result = MagicMock()
        result.text = text
        result.lang = lang
        stream.result = result
        streams.append(stream)
    recognizer.create_stream.side_effect = streams
    return recognizer


@pytest.fixture(autouse=True)
def _register_backend():
    if not SpeechRegistry.contains("sherpa-onnx"):
        SpeechRegistry.register_value("sherpa-onnx", SherpaOnnxBackend)


def _backend(tmp_path, **kwargs):
    kwargs.setdefault("model_dir", _make_model_dir(tmp_path))
    return SherpaOnnxBackend(**kwargs)


def test_sherpa_onnx_backend_registers():
    assert SpeechRegistry.contains("sherpa-onnx")


def test_model_dir_resolution():
    backend = SherpaOnnxBackend(model_dir="/abs/path")
    assert backend._model_dir == "/abs/path"

    backend = SherpaOnnxBackend(model_dir="~/models/x")
    assert backend._model_dir == os.path.expanduser("~/models/x")

    backend = SherpaOnnxBackend(model_dir="some-name")
    assert backend._model_dir.endswith(
        os.path.join(".openjarvis", "models", "some-name")
    )

    backend = SherpaOnnxBackend()
    assert backend._model_dir.endswith("parakeet-tdt-0.6b-v3")


def test_transcribe_returns_transcription_result(tmp_path):
    from openjarvis.speech._stubs import TranscriptionResult

    recognizer = _mock_recognizer(texts=(" hello world",), lang="en")
    backend = _backend(tmp_path)
    with patch.object(
        sherpa_module.sherpa_onnx.OfflineRecognizer,
        "from_transducer",
        return_value=recognizer,
    ) as factory:
        result = backend.transcribe(_make_wav(1.0), language="en", hotwords="x")

    assert isinstance(result, TranscriptionResult)
    assert result.text == "hello world"
    assert result.language == "en"
    assert result.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert len(result.segments) == 1
    assert result.segments[0].start == 0.0
    assert result.segments[0].end == pytest.approx(1.0, abs=0.05)
    # language/hotwords are accepted but ignored by this backend
    kwargs = factory.call_args.kwargs
    assert kwargs["model_type"] == "nemo_transducer"
    assert kwargs["num_threads"] == 4


def test_transcribe_empty_audio_short_circuits(tmp_path):
    backend = _backend(tmp_path)
    with patch.object(backend, "_decode_audio", return_value=np.zeros(0, np.float32)):
        with patch.object(
            sherpa_module.sherpa_onnx.OfflineRecognizer,
            "from_transducer",
        ) as factory:
            result = backend.transcribe(b"whatever")
    assert result.text == ""
    assert result.duration_seconds == 0.0
    factory.assert_not_called()


def test_transcribe_chunks_long_audio(tmp_path):
    """Audio beyond ~18 s is split; each chunk is decoded separately."""
    texts = (" first part", " second part")
    recognizer = _mock_recognizer(texts=texts)
    backend = _backend(tmp_path)

    # 25 s of loud noise → energy splits near the 15 s target.
    rng = np.random.default_rng(0)
    samples = (0.05 * rng.standard_normal(25 * _SAMPLE_RATE)).astype(np.float32)
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, _SAMPLE_RATE, format="WAV", subtype="PCM_16")

    with patch.object(
        sherpa_module.sherpa_onnx.OfflineRecognizer,
        "from_transducer",
        return_value=recognizer,
    ):
        result = backend.transcribe(buf.getvalue())

    assert recognizer.create_stream.call_count == 2
    assert result.text == "first part second part"
    assert len(result.segments) == 2
    assert result.segments[1].start > 10.0
    assert result.segments[1].start < result.segments[1].end


def test_missing_model_files_raise(tmp_path):
    backend = SherpaOnnxBackend(model_dir=str(tmp_path / "empty"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="encoder"):
        backend._ensure_model()
    assert "parakeet" in (backend.last_error() or "")
    assert backend.health() is False


def test_health_false_when_sherpa_onnx_missing(tmp_path):
    backend = _backend(tmp_path)
    with patch.object(sherpa_module, "sherpa_onnx", None):
        assert backend.health() is False
    assert "uv sync" in (backend.last_error() or "")


def test_health_captures_load_error(tmp_path):
    backend = _backend(tmp_path)
    with patch.object(
        sherpa_module.sherpa_onnx.OfflineRecognizer,
        "from_transducer",
        side_effect=RuntimeError("onnx session failed"),
    ):
        assert backend.health() is False
    assert "onnx session failed" in (backend.last_error() or "")


def test_model_loads_once(tmp_path):
    recognizer = _mock_recognizer(texts=(" one", " two"))
    backend = _backend(tmp_path)
    wav = _make_wav(0.5)
    with patch.object(
        sherpa_module.sherpa_onnx.OfflineRecognizer,
        "from_transducer",
        return_value=recognizer,
    ) as factory:
        backend.transcribe(wav)
        backend.transcribe(wav)
    assert factory.call_count == 1


def test_transcribe_error_sets_last_error(tmp_path):
    backend = _backend(tmp_path)
    with patch.object(backend, "_decode_audio", side_effect=RuntimeError("bad codec")):
        with pytest.raises(RuntimeError, match="bad codec"):
            backend.transcribe(b"x")
    assert "bad codec" in (backend.last_error() or "")


def test_supported_formats():
    backend = SherpaOnnxBackend.__new__(SherpaOnnxBackend)
    formats = backend.supported_formats()
    assert "wav" in formats
    assert "mp3" in formats
    assert "webm" in formats


def test_decode_audio_removes_temp_file(tmp_path):
    """The decoded temp file must not linger after transcription."""
    backend = _backend(tmp_path)
    paths = []
    real_ntf = sherpa_module.tempfile.NamedTemporaryFile

    def spy_ntf(*args, **kwargs):
        f = real_ntf(*args, **kwargs)
        paths.append(f.name)
        return f

    with patch.object(sherpa_module.tempfile, "NamedTemporaryFile", spy_ntf):
        samples = backend._decode_audio(_make_wav(0.5), "wav")

    assert samples.size > 0
    assert samples.dtype == np.float32
    assert paths and all(not os.path.exists(p) for p in paths)
