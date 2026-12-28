"""sherpa-onnx speech-to-text backend — local ONNX ASR (Parakeet TDT, ...).

Runs NVIDIA Parakeet TDT 0.6B v3 (25 languages) int8 on CPU via ONNX Runtime:
non-autoregressive decoding is ~2x faster than Whisper on GPU while using
zero VRAM, so it coexists with resident LLM servers without contention.

Model layout expected inside ``model_dir`` (downloaded from
``csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`` on Hugging Face)::

    encoder.int8.onnx  decoder.int8.onnx  joiner.int8.onnx  tokens.txt

``encoder.onnx``/``decoder.onnx``/``joiner.onnx`` (fp32) are accepted as
fallbacks when the ``*.int8.onnx`` variants are absent.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from typing import Iterator, List, Optional, Tuple

import numpy as np

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech._stubs import Segment, SpeechBackend, TranscriptionResult

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]

try:
    import av
except ImportError:
    av = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
_DEFAULT_MODEL_DIR = "parakeet-tdt-0.6b-v3"
# Offline transducer decoding degrades on long single clips (see the model
# card): split anything beyond ~18 s at the quietest nearby point.
_MAX_CHUNK_SECONDS = 18.0
_CHUNK_TARGET_SECONDS = 15.0
_CHUNK_SEARCH_SECONDS = 2.0

_ENCODER_CANDIDATES = ("encoder.int8.onnx", "encoder.onnx")
_DECODER_CANDIDATES = ("decoder.int8.onnx", "decoder.onnx")
_JOINER_CANDIDATES = ("joiner.int8.onnx", "joiner.onnx")
_TOKENS_CANDIDATES = ("tokens.txt",)


def _resolve_model_dir(model_dir: str) -> str:
    """Expand ``~`` and resolve bare names under ``~/.openjarvis/models/``."""
    if not model_dir:
        model_dir = _DEFAULT_MODEL_DIR
    expanded = os.path.expanduser(model_dir)
    if not os.path.isabs(expanded):
        expanded = os.path.join(
            os.path.expanduser("~/.openjarvis/models"), expanded
        )
    return expanded


def _first_existing(directory: str, names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            return path
    return None


@SpeechRegistry.register("sherpa-onnx")
class SherpaOnnxBackend(SpeechBackend):
    """Local ASR via sherpa-onnx offline recognizers (Parakeet TDT default)."""

    backend_id = "sherpa-onnx"
    supports_hotwords = False  # sherpa hotwords need a file, not inline text

    def __init__(
        self,
        model_dir: str = "",
        num_threads: int = 4,
        provider: str = "cpu",
        model_type: str = "nemo_transducer",
    ) -> None:
        self._model_dir = _resolve_model_dir(model_dir)
        self._num_threads = num_threads
        self._provider = provider
        self._model_type = model_type
        self._recognizer: Optional[object] = None
        self._model_lock = threading.Lock()
        self._last_error: Optional[str] = None

    def _ensure_model(self):
        """Lazy-load the recognizer on first use (thread-safe)."""
        if self._recognizer is None:
            with self._model_lock:
                if self._recognizer is None:
                    self._load_model()
        self._last_error = None
        return self._recognizer

    def _load_model(self) -> None:
        if sherpa_onnx is None:
            self._last_error = (
                "sherpa-onnx is not installed. "
                "Install with: uv sync --extra desktop"
            )
            raise ImportError(self._last_error)

        encoder = _first_existing(self._model_dir, _ENCODER_CANDIDATES)
        decoder = _first_existing(self._model_dir, _DECODER_CANDIDATES)
        joiner = _first_existing(self._model_dir, _JOINER_CANDIDATES)
        tokens = _first_existing(self._model_dir, _TOKENS_CANDIDATES)
        missing = [
            label
            for label, path in (
                ("encoder", encoder),
                ("decoder", decoder),
                ("joiner", joiner),
                ("tokens", tokens),
            )
            if path is None
        ]
        if missing:
            self._last_error = (
                f"sherpa-onnx model files missing in {self._model_dir}: "
                f"{', '.join(missing)}. Download e.g. "
                "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 "
                "from Hugging Face into ~/.openjarvis/models/."
            )
            raise FileNotFoundError(self._last_error)

        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=tokens,
                num_threads=self._num_threads,
                sample_rate=_SAMPLE_RATE,
                provider=self._provider,
                model_type=self._model_type,
            )
        except Exception as exc:
            self._last_error = str(exc)
            raise

    # -- audio -----------------------------------------------------------------

    def _decode_audio(self, audio: bytes, format: str) -> np.ndarray:
        """Decode audio bytes to float32 mono PCM at 16 kHz via PyAV."""
        if av is None:
            self._last_error = "PyAV (av) is not installed"
            raise ImportError(self._last_error)
        suffix = f".{format}" if not format.startswith(".") else format
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            with tmp:
                tmp.write(audio)
            tmp_path = tmp.name
        except Exception:
            os.unlink(tmp.name)
            raise
        try:
            resampler = av.AudioResampler(
                format="flt", layout="mono", rate=_SAMPLE_RATE
            )
            parts = []
            with av.open(tmp_path) as container:
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        parts.append(resampled.to_ndarray().reshape(-1))
                for resampled in resampler.resample(None):
                    parts.append(resampled.to_ndarray().reshape(-1))
            if not parts:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(parts).astype(np.float32, copy=False)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _iter_chunks(
        self, samples: np.ndarray
    ) -> Iterator[Tuple[np.ndarray, float]]:
        """Yield ``(chunk, start_seconds)`` slices within the model's limit."""
        max_len = int(_MAX_CHUNK_SECONDS * _SAMPLE_RATE)
        if samples.size <= max_len:
            yield samples, 0.0
            return

        # 25 ms analysis frames; find the quietest split near each ~15 s mark.
        # Frame energy via cumulative sum keeps memory O(n) on long audio.
        frame = int(0.025 * _SAMPLE_RATE)
        hop = int(0.010 * _SAMPLE_RATE)
        sq = samples.astype(np.float32) ** 2
        cum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        starts = np.arange(0, samples.size - frame + 1, hop)
        energy = np.sqrt(
            (cum[starts + frame] - cum[starts]) / frame + 1e-12
        )
        total_seconds = samples.size / _SAMPLE_RATE

        split_samples = []
        target = _CHUNK_TARGET_SECONDS
        search = int(_CHUNK_SEARCH_SECONDS / (hop / _SAMPLE_RATE))
        while target < total_seconds - 1.0:
            center = min(energy.size - 1, int(target * _SAMPLE_RATE / hop))
            lo = max(0, center - search)
            hi = min(energy.size, center + search)
            if hi > lo:
                idx = lo + int(np.argmin(energy[lo:hi]))
                split_samples.append(int(idx * hop + frame // 2))
            target += _CHUNK_TARGET_SECONDS

        prev = 0
        for point in split_samples:
            if point - prev >= _SAMPLE_RATE:  # keep chunks >= 1 s
                yield samples[prev:point], prev / _SAMPLE_RATE
                prev = point
        if samples.size - prev > 0:
            yield samples[prev:], prev / _SAMPLE_RATE

    # -- SpeechBackend ----------------------------------------------------------

    def transcribe(
        self,
        audio: bytes,
        *,
        format: str = "wav",
        language: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe audio bytes to text.

        ``language`` is accepted for interface compatibility but ignored:
        Parakeet v3 auto-detects among its 25 languages.
        """
        try:
            samples = self._decode_audio(audio, format)
            if samples.size == 0:
                return TranscriptionResult(text="", duration_seconds=0.0)

            recognizer = self._ensure_model()
            texts: List[str] = []
            segments: List[Segment] = []
            language_out: Optional[str] = None
            for chunk, offset in self._iter_chunks(samples):
                stream = recognizer.create_stream()
                stream.accept_waveform(_SAMPLE_RATE, chunk)
                recognizer.decode_stream(stream)
                result = stream.result
                text = (getattr(result, "text", "") or "").strip()
                if language_out is None:
                    language_out = getattr(result, "lang", None) or None
                if text:
                    texts.append(text)
                    segments.append(
                        Segment(
                            text=text,
                            start=offset,
                            end=offset + chunk.size / _SAMPLE_RATE,
                        )
                    )
        except Exception as exc:
            self._last_error = str(exc)
            raise

        self._last_error = None
        return TranscriptionResult(
            text=" ".join(texts).strip(),
            language=language_out,
            duration_seconds=samples.size / _SAMPLE_RATE,
            segments=segments,
        )

    def health(self) -> bool:
        """Check if the model files exist and the recognizer loads."""
        try:
            self._ensure_model()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.debug("sherpa-onnx health check failed: %s", exc)
            return False

    def last_error(self) -> Optional[str]:
        """Return the last model load or transcription error, if any."""
        return self._last_error

    def supported_formats(self) -> List[str]:
        """Supported audio formats (decoded via PyAV)."""
        return ["wav", "mp3", "m4a", "ogg", "flac", "webm"]


__all__ = ["SherpaOnnxBackend"]
