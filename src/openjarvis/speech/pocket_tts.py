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


# Onset cleaning: Pocket TTS generations open with a variable head — usually
# ~200 ms of digital silence (dead air before the first word), sometimes an
# abrupt full-level onset at higher sampling temperatures that makes the
# first word sound clipped. The head is trimmed (bounded, with a small
# pre-roll kept) and faded in.
_ONSET_MAX_SILENCE_SECONDS = 0.4
_ONSET_THRESHOLD = 0.003
_ONSET_PAD_SECONDS = 0.02
_ONSET_FADE_SECONDS = 0.008


def _onset_pad(sample_rate: int) -> int:
    return max(1, int(sample_rate * _ONSET_PAD_SECONDS))


def _onset_fade(sample_rate: int) -> int:
    return max(1, int(sample_rate * _ONSET_FADE_SECONDS))


def _onset_limit(sample_rate: int) -> int:
    return int(sample_rate * _ONSET_MAX_SILENCE_SECONDS)


def _first_audible(audio: Any) -> int:
    """Index of the first sample above the noise floor, -1 if none."""
    import numpy as np

    idx = np.nonzero(np.abs(audio) > _ONSET_THRESHOLD)[0]
    return int(idx[0]) if idx.size else -1


def _fade_head(audio: Any, sample_rate: int) -> Any:
    """Apply a short fade-in to the first samples of *audio*."""
    import numpy as np

    fade = min(_onset_fade(sample_rate), audio.size)
    if fade <= 1:
        return audio
    audio = audio.copy()
    audio[:fade] *= np.linspace(0.0, 1.0, fade)
    return audio


def _clean_onset_audio(audio: Any, sample_rate: int) -> Any:
    """Trim bounded leading dead air and fade the head in (full buffer)."""
    import numpy as np

    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    idx = _first_audible(x)
    if 0 <= idx <= _onset_limit(sample_rate):
        x = x[max(0, idx - _onset_pad(sample_rate)) :]
    return _fade_head(x, sample_rate)


def _iter_onset_clean(chunks: Any, sample_rate: int):
    """Yield *chunks* (numpy float32) with :func:`_clean_onset_audio` applied
    incrementally — the head is buffered only until the onset is located."""
    import numpy as np

    pad = _onset_pad(sample_rate)
    fade_n = _onset_fade(sample_rate)
    limit = _onset_limit(sample_rate)
    pending: list = []
    pending_n = 0
    cleaned = False

    for chunk in chunks:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if cleaned:
            yield chunk
            continue
        pending.append(chunk)
        pending_n += chunk.size
        if pending_n < fade_n:
            continue
        audio = pending[0] if len(pending) == 1 else np.concatenate(pending)
        idx = _first_audible(audio)
        if idx >= 0:
            cleaned = True
            head = audio[max(0, idx - pad) :]
            yield _fade_head(head, sample_rate)
        elif pending_n >= limit:
            # No audible onset within the search window — pass the head
            # through untouched rather than risk eating real audio.
            cleaned = True
            for held in pending:
                yield held
            pending = []
    if not cleaned:
        for held in pending:
            yield held


def _wsola_time_stretch(samples: Any, speed: float, sample_rate: int) -> Any:
    """WSOLA time-scale modification — pitch-preserving speed change.

    ``speed`` < 1 slows playback (longer output), > 1 speeds it up. Each
    output frame searches ±10 ms around its nominal input position for the
    offset that best correlates with the previous frame's tail, which keeps
    phase coherent on voiced speech. Returns float32 mono numpy.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0 or not np.isfinite(speed) or speed <= 0 or abs(speed - 1.0) < 1e-3:
        return x

    frame = max(64, int(round(sample_rate * 0.030)))  # 30 ms window
    hop_a = max(16, int(round(sample_rate * 0.010)))  # 10 ms analysis hop
    hop_s = int(round(hop_a / speed))  # synthesis hop: TSF = hop_s/hop_a
    if hop_s < 8 or hop_s >= int(frame * 0.9):
        # Degenerate stretch factor — overlap would collapse; keep native speed.
        return x
    max_shift = hop_a
    window = np.hanning(frame)
    overlap = frame - hop_s

    n_frames = x.size // hop_a + 1
    out = np.zeros((n_frames - 1) * hop_s + frame, dtype=np.float64)
    wsum = np.zeros_like(out)

    pad = frame + max_shift + hop_s + hop_a
    xp = np.concatenate([x, np.zeros(pad, dtype=np.float32)])

    out[0:frame] += xp[0:frame] * window
    wsum[0:frame] += window
    ref = xp[hop_s:frame]  # tail of frame 0, length = overlap
    for k in range(1, n_frames):
        nominal = k * hop_a
        seg = xp[nominal - max_shift : nominal + max_shift + overlap]
        if seg.size != 2 * max_shift + overlap:
            break
        # scores[j] correlates ref with the candidate starting at delta j-max_shift
        cands = np.lib.stride_tricks.sliding_window_view(seg, overlap)
        delta = int(np.argmax(cands @ ref)) - max_shift
        s_k = nominal + delta
        pos = k * hop_s
        out[pos : pos + frame] += xp[s_k : s_k + frame] * window
        wsum[pos : pos + frame] += window
        ref = xp[s_k + hop_s : s_k + frame]

    np.divide(out, np.maximum(wsum, 1e-8), out=out)
    target = int(round(x.size / speed))
    result = out[: min(out.size, target + hop_s)]
    # Fade the last ~10 ms to zero: the hard truncation (and the wsum→0
    # normalization at the edges) otherwise lands a click on the final
    # phoneme — heard as a "cassé" tail at every sentence end.
    fade = min(int(round(sample_rate * 0.010)), result.size)
    if fade > 1:
        result[-fade:] *= np.linspace(1.0, 0.0, fade)
    return result.astype(np.float32)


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
        max_chunk_tokens: int = 0,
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
        # Per-call text chunk cap (upstream default 50 tokens). Newer model
        # variants tolerate larger chunks — fewer chunk boundaries, smoother
        # prosody — but oversized chunks can skip words, so 0 keeps the
        # upstream default and callers raise it explicitly.
        self._max_chunk_tokens = max_chunk_tokens if max_chunk_tokens > 0 else None
        self._models: OrderedDict[str, Any] = OrderedDict()
        self._voice_states: OrderedDict[Tuple[int, str], Any] = OrderedDict()
        # Generation is documented as not thread-safe by upstream; inference
        # and cache eviction are both guarded by this lock.
        self._lock = threading.RLock()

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

    def _resolve(self, voice_id: str, speed: float) -> Tuple[Any, Any, str]:
        """Return ``(model, voice_state, language)`` for a synthesis request."""
        voice = voice_id or _DEFAULT_VOICE_ID
        language = self._lang_for_voice(voice)
        with self._lock:
            model = self._ensure_model(language)
            state = self._voice_state(model, voice)
        return model, state, language

    def _generation_kwargs(self) -> Dict[str, Any]:
        """Kwargs shared by ``generate_audio`` and ``generate_audio_stream``."""
        kwargs: Dict[str, Any] = {"frames_after_eos": self._frames_after_eos}
        if self._max_chunk_tokens is not None:
            kwargs["max_tokens"] = self._max_chunk_tokens
        return kwargs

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
            audio = model.generate_audio(state, text, **self._generation_kwargs())
        samples = audio.detach().cpu().numpy()
        samples = _wsola_time_stretch(samples, speed, model.sample_rate)
        samples = _clean_onset_audio(samples, model.sample_rate)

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

            if speed == 1.0:
                with self._lock:
                    stream = model.generate_audio_stream(
                        state, text, **self._generation_kwargs()
                    )

                    def _np_chunks() -> Iterator[Any]:
                        for chunk in stream:
                            yield np.asarray(
                                chunk.detach().cpu().numpy(),
                                dtype=np.float32,
                            ).reshape(-1)

                    for pcm in _iter_onset_clean(_np_chunks(), sample_rate):
                        yield pcm
                return
            # WSOLA needs the whole utterance for phase coherence: buffer the
            # synthesis, stretch, then re-chunk for playback.
            with self._lock:
                parts = [
                    chunk.detach().cpu().numpy()
                    for chunk in model.generate_audio_stream(
                        state, text, **self._generation_kwargs()
                    )
                ]
            audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            audio = _wsola_time_stretch(audio, speed, sample_rate)
            audio = _clean_onset_audio(audio, sample_rate)
            step = max(1, int(sample_rate * 0.1))
            for offset in range(0, audio.size, step):
                yield audio[offset : offset + step].astype(np.float32, copy=False)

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
