"""Faster-Whisper speech-to-text backend (local, CTranslate2-based)."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from inspect import signature
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

from openjarvis.core.registry import SpeechRegistry
from openjarvis.speech._stubs import Segment, SpeechBackend, TranscriptionResult

# The upstream imports are deferred to the first model load: importing
# faster-whisper pulls ctranslate2.converters, which imports torch — over a
# second of startup cost paid by every process that merely registers the
# backend, including setups that transcribe with another engine entirely.
# The module-level names stay patchable (tests inject mocks here, and
# ``None`` simulates the missing dependency): only the initial _UNSET
# sentinel triggers the lazy import — a patched value is never overwritten.
_UNSET = object()
WhisperModel = _UNSET  # type: ignore[assignment, misc]
ctranslate2 = None  # type: ignore[assignment]


def _ensure_imports() -> None:
    global WhisperModel, ctranslate2
    if WhisperModel is _UNSET:
        try:
            from faster_whisper import WhisperModel as _wm

            WhisperModel = _wm
        except ImportError:
            WhisperModel = None
    if ctranslate2 is None:
        try:
            import ctranslate2 as _ct2

            ctranslate2 = _ct2
        except ImportError:
            ctranslate2 = None


logger = logging.getLogger(__name__)


@SpeechRegistry.register("faster-whisper")
class FasterWhisperBackend(SpeechBackend):
    """Local speech-to-text using Faster-Whisper (CTranslate2)."""

    backend_id = "faster-whisper"
    supports_hotwords = True

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "float16",
        beam_size: int = 5,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._model: Optional[object] = None
        self._model_lock = threading.Lock()
        self._last_error: Optional[str] = None

    def _resolve_compute_type(self) -> str:
        """Pick a CTranslate2 compute type supported by the configured device."""
        if ctranslate2 is None:
            return self._compute_type

        try:
            supported = set(ctranslate2.get_supported_compute_types(self._device))
        except Exception as exc:
            logger.debug(
                "Could not inspect CTranslate2 compute types for %s: %s",
                self._device,
                exc,
            )
            return self._compute_type

        if self._compute_type in supported:
            return self._compute_type

        preferences = (
            ("int8", "float32", "int8_float32", "int16")
            if self._compute_type == "float16"
            else ("float32", "int8", "int8_float32", "int16")
        )
        fallback = next((value for value in preferences if value in supported), None)
        if fallback is None:
            return self._compute_type

        logger.warning(
            "CTranslate2 compute_type=%r is not supported on device=%r; "
            "using %r instead",
            self._compute_type,
            self._device,
            fallback,
        )
        return fallback

    def _ensure_model(self) -> WhisperModel:
        """Lazy-load the Whisper model on first use."""
        if self._model is None:
            # The voice channel warms the model in a background thread while
            # a transcription may start concurrently — never load it twice.
            with self._model_lock:
                if self._model is None:
                    self._load_model()
        self._last_error = None
        return self._model

    def _load_model(self) -> None:
        """Load the Whisper model. Callers must hold ``_model_lock``."""
        _ensure_imports()
        if WhisperModel is None:
            self._last_error = (
                "faster-whisper is not installed. "
                "Install with: uv sync --extra desktop"
            )
            raise ImportError(self._last_error)
        compute_type = self._resolve_compute_type()
        try:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=compute_type,
            )
        except RuntimeError as exc:
            # Co-resident inference servers (e.g. an ik_llama.cpp escalation
            # model) can leave too little VRAM for Whisper; degrade to CPU
            # int8 instead of failing the health check outright.
            if self._device != "auto" or "out of memory" not in str(exc).lower():
                raise
            logger.warning(
                "CUDA out of memory loading Faster-Whisper; "
                "falling back to CPU (int8): %s",
                exc,
            )
            self._model = WhisperModel(
                self._model_size, device="cpu", compute_type="int8"
            )
            self._device = "cpu"
            self._compute_type = "int8"

    def transcribe(
        self,
        audio: bytes,
        *,
        format: str = "wav",
        language: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe audio bytes using Faster-Whisper."""
        try:
            model = self._ensure_model()

            # Write audio to a temp file (faster-whisper needs a file path).
            # delete=False + manual unlink: on Windows an open
            # NamedTemporaryFile holds an exclusive handle, so PyAV's reopen
            # of tmp.name inside model.transcribe() fails with EACCES.
            suffix = f".{format}" if not format.startswith(".") else format
            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            try:
                with tmp:
                    tmp.write(audio)

                def transcribe_file(model):
                    # VAD is always on: without it, noise or silence fed to
                    # Whisper produces phantom transcriptions (subtitle credit
                    # hallucinations such as "Sous-titrage ST' 501"), which an
                    # always-on voice assistant would then act on.
                    kwargs: dict = {
                        "vad_filter": True,
                        # Hallucinations chain across segments when the decoder
                        # conditions on its own previous noise-driven output.
                        "condition_on_previous_text": False,
                    }
                    try:
                        transcribe_params = signature(model.transcribe).parameters
                    except (TypeError, ValueError):
                        transcribe_params = {}
                    # Older Faster-Whisper releases (and test doubles) may
                    # lack these keywords — same guard for both.
                    if self._beam_size and "beam_size" in transcribe_params:
                        kwargs["beam_size"] = self._beam_size
                    if language:
                        kwargs["language"] = language
                    if hotwords and "hotwords" in transcribe_params:
                        kwargs["hotwords"] = hotwords
                    segments_iter, info = model.transcribe(tmp.name, **kwargs)
                    # The iterator is lazy: CUDA errors can occur during iteration.
                    return list(segments_iter), info

                try:
                    segments_list, info = transcribe_file(model)
                except RuntimeError as exc:
                    message = str(exc).lower()
                    missing_cuda_library = any(
                        lib in message for lib in ("cublas", "cudnn", "cudart")
                    ) and any(
                        reason in message
                        for reason in (
                            "not found",
                            "cannot be loaded",
                            "could not load",
                            "failed to load",
                        )
                    )
                    cuda_oom = "out of memory" in message
                    if self._device != "auto" or not (
                        missing_cuda_library or cuda_oom
                    ):
                        raise
                    logger.warning(
                        "CUDA unavailable for Faster-Whisper; "
                        "falling back to CPU (int8): %s",
                        exc,
                    )
                    # Cache the working CPU backend rather than failing on CUDA
                    # for every recording. Explicit device choices are respected.
                    self._model = WhisperModel(
                        self._model_size, device="cpu", compute_type="int8"
                    )
                    self._device = "cpu"
                    self._compute_type = "int8"
                    segments_list, info = transcribe_file(self._model)
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError as unlink_exc:
                    logger.debug(
                        "Could not remove temp audio file %s: %s",
                        tmp.name,
                        unlink_exc,
                    )
        except Exception as exc:
            self._last_error = str(exc)
            raise

        # Build result
        text = "".join(seg.text for seg in segments_list).strip()
        segments = [
            Segment(
                text=seg.text.strip(),
                start=seg.start,
                end=seg.end,
                confidence=None,
            )
            for seg in segments_list
        ]

        self._last_error = None
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", None),
            confidence=getattr(info, "language_probability", None),
            duration_seconds=getattr(info, "duration", 0.0),
            segments=segments,
        )

    def health(self) -> bool:
        """Check if model is loaded or loadable."""
        try:
            self._ensure_model()
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.debug("Faster-Whisper health check failed: %s", exc)
            return False

    def last_error(self) -> Optional[str]:
        """Return the last model load or transcription error, if any."""
        return self._last_error

    def supported_formats(self) -> List[str]:
        """Supported audio formats (same as ffmpeg/Whisper)."""
        return ["wav", "mp3", "m4a", "ogg", "flac", "webm"]
