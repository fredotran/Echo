"""Smart Turn end-of-turn detection — semantic endpointing for voice turns.

Energy/silence endpointing cannot tell a mid-sentence pause from a finished
turn: it cuts speakers off mid-thought, or makes them wait through a fixed
silence budget. Smart Turn (pipecat-ai/smart-turn-v3, BSD-2) is a small
Whisper-tiny-encoder classifier that judges the last 8 seconds of audio —
grammar, intonation, pace — and answers "is this turn complete?" in tens of
milliseconds on CPU. It only runs when a pause starts, never continuously.

The Whisper log-mel feature extraction below is vendored from Pipecat's
``pipecat.audio.turn.smart_turn._whisper_features`` (BSD 2-Clause, portions
derived from Hugging Face Transformers, Apache-2.0) so no transformers or
librosa dependency is needed.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_WINDOW_SECONDS = 8
_WINDOW_SAMPLES = _SAMPLE_RATE * _WINDOW_SECONDS  # 128000
_DEFAULT_MODEL_NAME = "smart-turn-v3.2-cpu.onnx"
_MODEL_URL = (
    "https://huggingface.co/pipecat-ai/smart-turn-v3"
    "/resolve/main/smart-turn-v3.2-cpu.onnx"
)
_MODELS_DIR = os.path.expanduser("~/.openjarvis/models")

# ---------------------------------------------------------------------------
# Whisper log-mel features — vendored from Pipecat (BSD 2-Clause, portions
# Apache-2.0 from Hugging Face Transformers). Mirrors
# transformers.WhisperFeatureExtractor(chunk_length=8) exactly.
# ---------------------------------------------------------------------------

_N_FFT = 400
_HOP_LENGTH = 160
_N_MELS = 80
_MEL_FLOOR = 1e-10
_NORM_VARIANCE_EPS = 1e-7


def _hertz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    freq = np.atleast_1d(np.asarray(freq, dtype=np.float64))
    mels = 3.0 * freq / 200.0
    log_region = freq >= min_log_hertz
    mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    freq[log_region] = min_log_hertz * np.exp(
        logstep * (mels[log_region] - min_log_mel)
    )
    return freq


def _build_mel_filterbank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> np.ndarray:
    mel_min = float(
        _hertz_to_mel_slaney(np.array([min_frequency], dtype=np.float64))[0]
    )
    mel_max = float(
        _hertz_to_mel_slaney(np.array([max_frequency], dtype=np.float64))[0]
    )
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (
        filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters]
    )
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters


def _periodic_hann_window(window_length: int) -> np.ndarray:
    return np.hanning(window_length + 1)[:-1]


_HANN_WINDOW = _periodic_hann_window(_N_FFT)
_MEL_FILTERS = _build_mel_filterbank(
    num_frequency_bins=_N_FFT // 2 + 1,
    num_mel_filters=_N_MELS,
    min_frequency=0.0,
    max_frequency=_SAMPLE_RATE / 2.0,
    sampling_rate=_SAMPLE_RATE,
)


def _power_spectrogram(
    waveform: np.ndarray,
    window: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    pad = frame_length // 2
    padded = np.pad(waveform.astype(np.float64), (pad, pad), mode="reflect")
    win = window.astype(np.float64)
    windows = sliding_window_view(padded, frame_length)[::hop_length]
    spec = np.fft.rfft(windows * win, axis=-1)
    return (np.abs(spec) ** 2).T


def compute_whisper_log_mel_features(audio: np.ndarray) -> np.ndarray:
    """Whisper-style log-mel features for Smart Turn, shape ``(80, 800)``.

    Matches Pipecat's vendored numpy implementation of
    ``transformers.WhisperFeatureExtractor(chunk_length=8)`` with
    ``do_normalize=True``: zero-mean unit-variance waveform normalization
    happens before the spectrogram. Input must be exactly 128000 samples
    (padded/truncated by the caller); shorter input is zero-padded at the
    end, longer input truncated to the leading window.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.size < _WINDOW_SAMPLES:
        x = np.pad(x, (0, _WINDOW_SAMPLES - x.size), mode="constant")
    elif x.size > _WINDOW_SAMPLES:
        x = x[:_WINDOW_SAMPLES]

    x = (x - x.mean()) / np.sqrt(x.var() + _NORM_VARIANCE_EPS)

    magnitudes = _power_spectrogram(x, _HANN_WINDOW, _N_FFT, _HOP_LENGTH)
    mel_spec = np.maximum(_MEL_FLOOR, _MEL_FILTERS.T @ magnitudes)
    log_spec = np.log10(mel_spec)
    log_spec = log_spec[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


def resolve_model_path(model_path: str = "") -> str:
    """Resolve the ONNX path; empty/bare names live under ~/.openjarvis/models/."""
    if not model_path:
        return os.path.join(_MODELS_DIR, _DEFAULT_MODEL_NAME)
    expanded = os.path.expanduser(model_path)
    if not os.path.isabs(expanded):
        expanded = os.path.join(_MODELS_DIR, expanded)
    return expanded


def download_model(dest: str, url: str = _MODEL_URL) -> str:
    """Download the Smart Turn ONNX weights (8.7 MB) atomically."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    logger.info("Downloading Smart Turn model from %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    logger.info("Smart Turn model saved to %s", dest)
    return dest


class SmartTurnDetector:
    """End-of-turn classifier over the trailing audio window.

    Lazy: nothing is downloaded or loaded until the first ``predict`` /
    ``warmup`` call, so voice startup never blocks on it. When onnxruntime
    or the weights are missing the detector reports itself unavailable and
    callers fall back to plain silence endpointing.
    """

    def __init__(self, model_path: str = "", num_threads: int = 2) -> None:
        self._model_path = resolve_model_path(model_path)
        self._num_threads = num_threads
        self._session = None
        self._failed = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return ort is not None and not self._failed

    def _ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._failed or ort is None:
            return False
        try:
            if not os.path.isfile(self._model_path):
                download_model(self._model_path)
            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = self._num_threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(self._model_path, sess_options=so)
            # Warmup: the first real run otherwise pays graph initialization.
            self._run(np.zeros(_WINDOW_SAMPLES, dtype=np.float32))
            logger.info("Smart Turn end-of-turn detector ready (%s)", self._model_path)
            return True
        except Exception as exc:
            self._failed = True
            logger.warning(
                "Smart Turn detector unavailable (%s) — falling back to "
                "silence endpointing",
                exc,
            )
            return False

    def warmup(self) -> bool:
        """Load the model now (call from a background thread at startup)."""
        return self._ensure_session()

    def _run(self, window: np.ndarray) -> float:
        log_mel = compute_whisper_log_mel_features(window)
        input_features = np.expand_dims(log_mel, axis=0)
        outputs = self._session.run(None, {"input_features": input_features})
        return float(np.asarray(outputs[0])[0].item())

    def predict(self, pcm_frames: list) -> float:
        """Probability in [0, 1] that the turn is complete.

        ``pcm_frames`` are int16 16 kHz mono chunks as captured; the trailing
        8 seconds are judged, with zeros padding the front of shorter
        utterances (speech sits at the end of the window). Returns -1.0 when
        the detector is unavailable — callers must treat that as
        "no opinion" and fall back.
        """
        if not self._ensure_session():
            return -1.0
        samples = np.concatenate(
            [np.frombuffer(frame, dtype=np.int16) for frame in pcm_frames]
        ).astype(np.float32) / 32768.0
        if samples.size > _WINDOW_SAMPLES:
            window = samples[-_WINDOW_SAMPLES:]
        else:
            window = np.pad(
                samples, (_WINDOW_SAMPLES - samples.size, 0), mode="constant"
            )
        try:
            with self._lock:
                return self._run(window)
        except Exception:
            logger.debug("Smart Turn inference failed", exc_info=True)
            return -1.0
