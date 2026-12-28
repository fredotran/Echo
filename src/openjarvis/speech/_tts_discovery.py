"""Auto-discover available text-to-speech backends.

Mirrors ``speech/_discovery.py``, which does the same for speech-to-text. The
selection rules used to live in ``cli/_voice_chat.py``; they moved here so the
API server can reuse them instead of importing from the CLI package.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from openjarvis.speech.elevenlabs_tts import _DEFAULT_VOICE_ID as _ELEVENLABS_VOICE_ID

if TYPE_CHECKING:
    from openjarvis.core.config import JarvisConfig

logger = logging.getLogger(__name__)

# Priority order: local first, then cloud.
TTS_BACKEND_ORDER = ("kokoro", "pocket_tts", "openai_tts", "cartesia", "elevenlabs")

# Voice IDs are backend-specific and NOT portable. ``speech.voice_id`` applies
# only to ``speech.tts_backend``; if synthesis falls back to another backend we
# use that backend's own default rather than passing an unrecognized ID through.
BACKEND_DEFAULT_VOICE = {
    "kokoro": "bm_george",  # British male
    "pocket_tts": "alba",  # English catalog voice
    "openai_tts": "onyx",  # deepest OpenAI preset
    "cartesia": "",  # no safe static default; let Cartesia choose
    "elevenlabs": _ELEVENLABS_VOICE_ID,
}


def default_voice_for(backend_id: str) -> str:
    """Return the fallback voice ID for *backend_id*, or an empty string."""
    return BACKEND_DEFAULT_VOICE.get(backend_id, "")


def backend_kwargs(
    key: str, config: Optional["JarvisConfig"]
) -> dict[str, Any]:
    """Backend-specific constructor kwargs resolved from *config*.

    Currently only pocket_tts consumes ``speech.tts_*`` knobs; every other
    backend gets ``{}`` and is built with its own defaults.
    """
    if key == "pocket_tts" and config is not None:
        speech = getattr(config, "speech", None)
        if speech is not None:
            eos_threshold = float(getattr(speech, "tts_eos_threshold", 0.0) or 0.0)
            noise_clamp = float(getattr(speech, "tts_noise_clamp", 0.0) or 0.0)
            return {
                "default_language": (
                    getattr(speech, "tts_model", "") or "english"
                ),
                "temp": getattr(speech, "tts_temperature", 0.0) or None,
                "sampler_decode_steps": int(
                    getattr(speech, "tts_decode_steps", 0) or 0
                ),
                "quantize": bool(getattr(speech, "tts_quantize", False)),
                "eos_threshold": eos_threshold or None,
                "noise_clamp": noise_clamp or None,
                "frames_after_eos": int(
                    getattr(speech, "tts_frames_after_eos", 0) or 0
                ),
                "max_chunk_tokens": int(
                    getattr(speech, "tts_chunk_tokens", 0) or 0
                ),
            }
    return {}


def get_tts_backend(
    preferred: str = "",
    *,
    config: Optional["JarvisConfig"] = None,
    attempted: Optional[set[str]] = None,
) -> Optional[Any]:
    """Return the first healthy TTS backend, preferring *preferred*.

    ``attempted`` lets a caller carry state across calls so a backend that
    already failed is not retried; it is mutated in place. ``config`` feeds
    backend-specific options (currently only pocket_tts quality knobs).
    """
    # Import triggers built-in backend registration only when voice output is
    # actually requested.
    import openjarvis.speech  # noqa: F401
    from openjarvis.core.registry import TTSRegistry

    seen = attempted if attempted is not None else set()

    for key in dict.fromkeys((preferred, *TTS_BACKEND_ORDER)):
        if not key or key in seen:
            continue
        seen.add(key)
        if not TTSRegistry.contains(key):
            continue
        try:
            candidate = TTSRegistry.get(key)(**backend_kwargs(key, config))
            if candidate.health():
                return candidate
        except Exception:
            logger.debug("TTS backend %s unavailable", key, exc_info=True)
            continue
    return None


def voice_preferences(config: "JarvisConfig") -> tuple[str, str, float]:
    """Resolve ``(tts_backend, voice_id, speed)`` from *config*."""
    speech = getattr(config, "speech", None)
    return (
        getattr(speech, "tts_backend", "kokoro") or "kokoro",
        getattr(speech, "voice_id", "") or "",
        float(getattr(speech, "voice_speed", 1.0)),
    )


__all__ = [
    "BACKEND_DEFAULT_VOICE",
    "TTS_BACKEND_ORDER",
    "backend_kwargs",
    "default_voice_for",
    "get_tts_backend",
    "voice_preferences",
]
