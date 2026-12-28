"""Pocket TTS backend — Kyutai's lightweight streaming TTS, runs locally on CPU.

Requires the pocket-tts package: pip install pocket-tts
Falls back gracefully if not installed.

Pocket TTS models are language-specific (``english``, ``french``, ``german``,
``portuguese``, ``italian``, ``spanish``, ``dutch`` — with optional larger
``*_24l`` variants). This backend lazily loads one model per language, mirroring
the per-language pipeline cache of the Kokoro backend. The language is inferred
from the voice ID for catalog voices (``estelle`` is French, ``giovanni``
Italian, ...); custom voices — a local wav for voice cloning, an exported
``.safetensors`` voice state, or an ``hf://`` URI — use the configurable default
language.

Voice cloning: pass the path of a clean ~10 s wav sample as ``voice_id``. The
resulting voice state can be exported once with ``pocket-tts export-voice`` and
the ``.safetensors`` file used directly afterwards, which loads much faster.
"""

from __future__ import annotations

import io
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Tuple

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

# Catalog voices whose language is not English — everything else in the
# catalog is an English voice. Custom voices (paths, hf:// URIs) cannot be
# mapped and fall back to the configured default language.
_VOICE_TO_LANGUAGE: Dict[str, str] = {
    "estelle": "french",
    "giovanni": "italian",
    "lola": "spanish",
    "juergen": "german",
    "rafael": "portuguese",
}

_DEFAULT_VOICE_ID = "alba"
_IMPORT_LOCK = threading.RLock()


def _import_pocket_tts() -> Any:
    """Import ``pocket_tts`` lazily — it pulls torch, which must never load
    at ``import openjarvis.cli`` time."""
    with _IMPORT_LOCK:
        import pocket_tts

        return pocket_tts


@TTSRegistry.register("pocket_tts")
class PocketTTSBackend(TTSBackend):
    """Pocket TTS — local CPU streaming voice synthesis, multilingual."""

    backend_id = "pocket_tts"

    def __init__(
        self,
        *,
        default_language: str = "english",
        max_cached_models: int = 2,
        max_cached_voices: int = 8,
        temp: float | None = None,
        sampler_decode_steps: int = 0,
        quantize: bool = False,
        eos_threshold: float | None = None,
        noise_clamp: float | None = None,
        frames_after_eos: int = 0,
    ) -> None:
        if max_cached_models < 1:
            raise ValueError("max_cached_models must be at least 1")
        if max_cached_voices < 1:
            raise ValueError("max_cached_voices must be at least 1")
        self._default_language = default_language
        self._max_cached_models = max_cached_models
        self._max_cached_voices = max_cached_voices
        # Generation knobs are baked into the model at load time upstream;
        # they apply to every cached language model this backend serves.
        self._temp = temp if temp is not None and temp > 0 else None
        self._sampler_decode_steps = (
            sampler_decode_steps if sampler_decode_steps > 0 else 0
        )
        self._quantize = quantize
        self._eos_threshold = eos_threshold
        self._noise_clamp = noise_clamp
        # 0 keeps the upstream per-text auto value; >0 fixes the number of
        # audio frames generated after end-of-sequence detection.
        self._frames_after_eos = frames_after_eos if frames_after_eos > 0 else None
        self._models: OrderedDict[str, Any] = OrderedDict()
        self._voice_states: OrderedDict[Tuple[int, str], Any] = OrderedDict()
        # Generation is documented as not thread-safe by upstream; inference
        # and cache eviction are both guarded by this lock.
        self._lock = threading.RLock()
        self._speed_warned = False

    # -- language / voice resolution -----------------------------------------

    def _lang_for_voice(self, voice_id: str) -> str:
        """Return the Pocket TTS language for a catalog voice ID.

        Only catalog names can be mapped; file paths, ``hf://`` URIs and
        unknown names use the configured default language.
        """
        return _VOICE_TO_LANGUAGE.get(voice_id, self._default_language)

    # -- model / voice-state caches -------------------------------------------

    def _ensure_model(self, language: str) -> Any:
        """Lazily load and retain a bounded LRU of language models."""
        with self._lock:
            model = self._models.get(language)
            if model is not None:
                self._models.move_to_end(language)
                return model
            try:
                TTSModel = _import_pocket_tts().TTSModel
            except ImportError as exc:
                raise RuntimeError(
                    "pocket-tts package not installed. "
                    "Install with: pip install pocket-tts"
                ) from exc
            try:
                load_kwargs: Dict[str, Any] = {}
                if self._temp is not None:
                    load_kwargs["temp"] = self._temp
                if self._sampler_decode_steps:
                    load_kwargs["sampler_decode_steps"] = self._sampler_decode_steps
                if self._quantize:
                    load_kwargs["quantize"] = True
                if self._eos_threshold is not None:
                    load_kwargs["eos_threshold"] = self._eos_threshold
                if self._noise_clamp is not None:
                    load_kwargs["noise_clamp"] = self._noise_clamp
                model = TTSModel.load_model(language=language, **load_kwargs)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Pocket TTS model for language {language!r}: {exc}"
                ) from exc
            self._models[language] = model
            if len(self._models) > self._max_cached_models:
                _, evicted = self._models.popitem(last=False)
                # Voice states embed model-specific tensors; drop the ones
                # belonging to the evicted model.
                evicted_id = id(evicted)
                del evicted
                self._voice_states = OrderedDict(
                    (key, state)
                    for key, state in self._voice_states.items()
                    if key[0] != evicted_id
                )
            return model

    def _voice_state(self, model: Any, voice_id: str) -> Any:
        """Return a cached voice conditioning state for *voice_id*."""
        key = (id(model), voice_id or _DEFAULT_VOICE_ID)
        with self._lock:
            state = self._voice_states.get(key)
            if state is not None:
                self._voice_states.move_to_end(key)
                return state
            state = model.get_state_for_audio_prompt(key[1])
            self._voice_states[key] = state
            if len(self._voice_states) > self._max_cached_voices:
                self._voice_states.popitem(last=False)
            return state

    def close(self) -> None:
        """Release every cached model and voice state."""
        with self._lock:
            self._models.clear()
            self._voice_states.clear()

    # -- synthesis ------------------------------------------------------------

    def _resolve(
        self, voice_id: str, speed: float
    ) -> Tuple[Any, Any, str]:
        """Return ``(model, voice_state, language)`` for a synthesis request."""
        if speed != 1.0 and not self._speed_warned:
            self._speed_warned = True
            logger.warning(
                "Pocket TTS does not support speed adjustment; "
                "voice_speed=%s is ignored",
                speed,
            )
        voice = voice_id or _DEFAULT_VOICE_ID
        language = self._lang_for_voice(voice)
        with self._lock:
            model = self._ensure_model(language)
            state = self._voice_state(model, voice)
        return model, state, language

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = _DEFAULT_VOICE_ID,
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        import soundfile as sf

        model, state, language = self._resolve(voice_id, speed)
        with self._lock:
            audio = model.generate_audio(
                state, text, frames_after_eos=self._frames_after_eos
            )
        samples = audio.detach().cpu().numpy()

        buf = io.BytesIO()
        sf.write(buf, samples, model.sample_rate, format=output_format.upper())
        buf.seek(0)

        return TTSResult(
            audio=buf.read(),
            format=output_format,
            voice_id=voice_id,
            sample_rate=model.sample_rate,
            duration_seconds=len(samples) / model.sample_rate,
            metadata={"backend": "pocket_tts", "language": language},
        )

    def synthesize_stream(
        self,
        text: str,
        *,
        voice_id: str = _DEFAULT_VOICE_ID,
        speed: float = 1.0,
    ) -> Tuple[int, Iterator[Any]]:
        """Return ``(sample_rate, chunk_iterator)`` for streaming playback.

        Chunks are float32 mono numpy arrays yielded as generation progresses —
        the first one is available after roughly 100–200 ms. Optional capability
        beyond the ``TTSBackend`` ABC; callers must feature-detect it.

        The iterator holds the backend lock while being consumed: Pocket TTS
        generation is not thread-safe, and playback is serialized by the voice
        channel anyway.
        """
        model, state, _ = self._resolve(voice_id, speed)
        sample_rate = model.sample_rate

        def _chunks() -> Iterator[Any]:
            import numpy as np

            with self._lock:
                for chunk in model.generate_audio_stream(
                    state, text, frames_after_eos=self._frames_after_eos
                ):
                    yield chunk.detach().cpu().numpy().astype(np.float32, copy=False)

        return sample_rate, _chunks()

    def available_voices(self) -> List[str]:
        # One voice per non-English language, plus a subset of the English
        # catalog. Any local wav / safetensors / hf:// voice also works.
        return [
            "estelle",  # French
            "giovanni",  # Italian
            "lola",  # Spanish
            "juergen",  # German
            "rafael",  # Portuguese
            "alba",  # English
            "anna",
            "charles",
            "eve",
            "george",
            "marius",
        ]

    def health(self) -> bool:
        with self._lock:
            try:
                self._ensure_model(self._default_language)
                return True
            except RuntimeError:
                return False
