"""Tests for the Pocket TTS (Kyutai) backend with a fully fake pocket_tts module."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from openjarvis.core.registry import TTSRegistry

# Importing anything from openjarvis.speech at collection time triggers the
# package's backend auto-registration exactly once per session; the per-test
# registry cleanup in conftest relies on that ordering.
from openjarvis.speech.tts import TTSResult


class FakeTensor:
    """Mimics the torch tensor chain used by the backend (detach/cpu/numpy)."""

    def __init__(self, samples):
        self._samples = np.asarray(samples, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._samples


class FakeModel:
    sample_rate = 24000
    load_count = 0
    load_kwargs = []

    def __init__(self, language):
        self.language = language
        self.voices_requested = []
        self.generated = []

    @classmethod
    def load_model(cls, language=None, **kwargs):
        cls.load_count += 1
        cls.load_kwargs.append(kwargs)
        return cls(language or "english")

    def get_state_for_audio_prompt(self, voice):
        self.voices_requested.append(voice)
        return {"voice": voice}

    def generate_audio(self, state, text, **kwargs):
        self.generated.append(("full", state, text, kwargs))
        return FakeTensor([0.0] * 2400)  # 0.1 s of audio

    def generate_audio_stream(self, state, text, **kwargs):
        self.generated.append(("stream", state, text, kwargs))
        for _ in range(3):
            yield FakeTensor([0.0] * 800)


def _fake_package(monkeypatch) -> None:
    FakeModel.load_count = 0
    FakeModel.load_kwargs = []
    fake = types.SimpleNamespace(TTSModel=FakeModel)
    monkeypatch.setitem(sys.modules, "pocket_tts", fake)


@pytest.fixture()
def backend(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    return PocketTTSBackend()


def test_registered():
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    TTSRegistry.register_value("pocket_tts", PocketTTSBackend)
    assert TTSRegistry.contains("pocket_tts")


def test_health_false_without_package(monkeypatch):
    import importlib.util

    from openjarvis.speech.pocket_tts import PocketTTSBackend

    if importlib.util.find_spec("pocket_tts") is not None:
        pytest.skip("pocket-tts installed (openjarvis[voice]); health() is True")

    monkeypatch.delitem(sys.modules, "pocket_tts", raising=False)
    assert PocketTTSBackend().health() is False


def test_catalog_voice_language_inference(backend):
    assert backend._lang_for_voice("estelle") == "french"
    assert backend._lang_for_voice("giovanni") == "italian"
    assert backend._lang_for_voice("lola") == "spanish"
    assert backend._lang_for_voice("juergen") == "german"
    assert backend._lang_for_voice("rafael") == "portuguese"
    assert backend._lang_for_voice("alba") == "english"


def test_custom_voice_uses_default_language(backend):
    # A wav path or hf:// URI cannot be mapped — falls back to the default.
    assert backend._lang_for_voice("./my_voice.wav") == "english"
    assert backend._lang_for_voice("hf://kyutai/tts-voices/x.wav") == "english"


def test_default_language_configurable(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(default_language="french")
    assert backend._lang_for_voice("./my_voice.wav") == "french"


def test_synthesize_produces_wav(backend):
    result = backend.synthesize("Bonjour le monde", voice_id="estelle")
    assert isinstance(result, TTSResult)
    assert result.audio[:4] == b"RIFF"  # valid WAV header
    assert result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(0.1)
    assert result.metadata["language"] == "french"


def test_model_cached_per_language(backend):
    backend.synthesize("un", voice_id="estelle")
    backend.synthesize("two", voice_id="alba")
    backend.synthesize("trois", voice_id="estelle")  # cache hit
    assert FakeModel.load_count == 2


def test_voice_state_cached(backend):
    backend.synthesize("un", voice_id="estelle")
    backend.synthesize("deux", voice_id="estelle")
    model = backend._models["french"]
    assert model.voices_requested == ["estelle"]  # only one state computation


def test_empty_voice_id_falls_back_to_catalog_default(backend):
    backend.synthesize("hello", voice_id="")
    model = backend._models["english"]
    assert model.voices_requested == ["alba"]


def test_synthesize_stream_yields_float32_chunks(backend):
    sample_rate, chunks = backend.synthesize_stream("Bonjour", voice_id="estelle")
    assert sample_rate == 24000
    collected = list(chunks)
    assert len(collected) == 3
    assert all(c.dtype == np.float32 for c in collected)
    model = backend._models["french"]
    assert model.generated[0][0] == "stream"


def test_speed_scales_output_duration(backend):
    normal = backend.synthesize("hello", voice_id="alba", speed=1.0)
    slower = backend.synthesize("hello", voice_id="alba", speed=0.8)
    faster = backend.synthesize("hello", voice_id="alba", speed=1.25)
    assert slower.duration_seconds == pytest.approx(
        normal.duration_seconds / 0.8, rel=0.15
    )
    assert faster.duration_seconds == pytest.approx(
        normal.duration_seconds / 1.25, rel=0.15
    )


def test_wsola_preserves_pitch_and_length():
    from openjarvis.speech.pocket_tts import _wsola_time_stretch

    sr = 24000
    t = np.arange(sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    out = _wsola_time_stretch(tone, 0.8, sr)
    assert out.dtype == np.float32
    assert len(out) == pytest.approx(len(tone) / 0.8, rel=0.05)
    assert np.isfinite(out).all()
    assert np.abs(out).max() > 0.05  # energy preserved, not silence


def test_wsola_passthrough_on_unity_and_degenerate():
    from openjarvis.speech.pocket_tts import _wsola_time_stretch

    x = np.zeros(2400, dtype=np.float32)
    for bad in (1.0, 0.0, -1.0):
        out = _wsola_time_stretch(x, bad, 24000)
        assert out.shape == x.shape
        assert np.array_equal(out, x)


def test_model_eviction_drops_voice_states(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(max_cached_models=1)
    backend.synthesize("un", voice_id="estelle")
    french_model = backend._models["french"]
    backend.synthesize("two", voice_id="alba")  # evicts the french model

    assert "french" not in backend._models
    assert not any(key[0] == id(french_model) for key in backend._voice_states)


def test_available_voices_covers_languages(backend):
    voices = backend.available_voices()
    for voice in ("estelle", "giovanni", "lola", "juergen", "rafael", "alba"):
        assert voice in voices


def test_generation_knobs_reach_load_model(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(temp=0.5, sampler_decode_steps=4, quantize=True)
    backend.synthesize("hello", voice_id="alba")
    assert FakeModel.load_kwargs == [
        {"temp": 0.5, "sampler_decode_steps": 4, "quantize": True}
    ]


def test_default_knobs_pass_nothing_extra(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend()
    backend.synthesize("hello", voice_id="alba")
    assert FakeModel.load_kwargs == [{}]


def test_nonpositive_knobs_fall_back_to_defaults(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(temp=0.0, sampler_decode_steps=-2)
    backend.synthesize("hello", voice_id="alba")
    assert FakeModel.load_kwargs == [{}]


def test_eos_threshold_and_noise_clamp_reach_load_model(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(eos_threshold=-0.5, noise_clamp=3.0)
    backend.synthesize("hello", voice_id="alba")
    assert FakeModel.load_kwargs == [{"eos_threshold": -0.5, "noise_clamp": 3.0}]


def test_frames_after_eos_reaches_generation(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(frames_after_eos=8)
    backend.synthesize("hello", voice_id="alba")
    _, chunks = backend.synthesize_stream("hi", voice_id="alba")
    list(chunks)  # consume the generator so generate_audio_stream runs
    model = backend._models["english"]
    assert model.generated[0][3] == {"frames_after_eos": 8}
    assert model.generated[1][3] == {"frames_after_eos": 8}


def test_clean_onset_audio_trims_leading_silence():
    from openjarvis.speech.pocket_tts import _clean_onset_audio

    sr = 24000
    silence = np.zeros(int(sr * 0.25), dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 200 * np.arange(sr // 10) / sr).astype(np.float32)
    audio = np.concatenate([silence, tone])
    out = _clean_onset_audio(audio, sr)
    # ~0.25 s of dead air is trimmed down to the small pre-roll pad.
    assert len(out) < len(audio) - int(sr * 0.2)
    assert len(out) > len(tone)
    assert np.abs(out).max() > 0.05


def test_clean_onset_audio_fades_abrupt_onset():
    from openjarvis.speech.pocket_tts import _clean_onset_audio

    sr = 24000
    # Audio starting at full level on sample 0 — the "cut first word" case.
    audio = (0.3 * np.ones(sr, dtype=np.float32)).astype(np.float32)
    out = _clean_onset_audio(audio, sr)
    assert len(out) == len(audio)  # nothing trimmed — onset is immediate
    assert out[0] == pytest.approx(0.0, abs=1e-6)  # fade starts at zero
    assert out[int(sr * 0.02)] > 0.2  # level restored after the fade


def test_clean_onset_audio_passthrough_on_all_silence():
    from openjarvis.speech.pocket_tts import _clean_onset_audio

    audio = np.zeros(4800, dtype=np.float32)
    out = _clean_onset_audio(audio, 24000)
    assert len(out) == len(audio)
    assert np.array_equal(out, audio)


def test_iter_onset_clean_trims_and_preserves_chunks():
    from openjarvis.speech.pocket_tts import _iter_onset_clean

    sr = 24000
    silence = np.zeros(4800, dtype=np.float32)  # 200 ms
    tone = 0.2 * np.ones(2400, dtype=np.float32)
    chunks = iter([silence, tone])
    out = list(_iter_onset_clean(chunks, sr))
    audio = np.concatenate(out)
    assert len(audio) < len(silence) + len(tone) - int(sr * 0.15)
    assert audio[0] == pytest.approx(0.0, abs=1e-6)


def test_iter_onset_clean_all_silence_keeps_chunking():
    from openjarvis.speech.pocket_tts import _iter_onset_clean

    chunks = [np.zeros(800, dtype=np.float32) for _ in range(3)]
    out = list(_iter_onset_clean(iter(chunks), 24000))
    assert len(out) == 3  # under the search limit — chunks pass through
    for o, c in zip(out, chunks):
        assert np.array_equal(o, c)


def test_frames_after_eos_defaults_to_auto(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend()
    backend.synthesize("hello", voice_id="alba")
    model = backend._models["english"]
    # None keeps the upstream per-text auto value.
    assert model.generated[0][3] == {"frames_after_eos": None}


def test_max_chunk_tokens_reaches_generation(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend(max_chunk_tokens=120)
    backend.synthesize("hello", voice_id="alba")
    _, chunks = backend.synthesize_stream("hi", voice_id="alba")
    list(chunks)  # consume so generate_audio_stream runs (speed == 1.0 path)
    _, chunks = backend.synthesize_stream("yo", voice_id="alba", speed=0.8)
    list(chunks)  # buffered WSOLA path
    model = backend._models["english"]
    # synthesize + both stream paths all carry the chunk cap upstream.
    assert len(model.generated) == 3
    for call in model.generated:
        assert call[3]["max_tokens"] == 120
        assert "frames_after_eos" in call[3]


def test_max_chunk_tokens_unset_keeps_upstream_default(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    backend = PocketTTSBackend()
    backend.synthesize("hello", voice_id="alba")
    model = backend._models["english"]
    # No max_tokens key: upstream MAX_TOKEN_PER_CHUNK (50) applies.
    assert "max_tokens" not in model.generated[0][3]


def test_discovery_passes_speech_config_knobs(monkeypatch):
    _fake_package(monkeypatch)
    from openjarvis.speech._tts_discovery import get_tts_backend
    from openjarvis.speech.pocket_tts import PocketTTSBackend

    # conftest wipes the registry per test; re-register like test_registered.
    TTSRegistry.register_value("pocket_tts", PocketTTSBackend)

    speech = types.SimpleNamespace(
        tts_model="english_18m_refl_2026-10",
        tts_temperature=0.45,
        tts_decode_steps=2,
        tts_quantize=True,
        tts_eos_threshold=-0.5,
        tts_noise_clamp=0.0,
        tts_frames_after_eos=6,
        tts_chunk_tokens=120,
    )
    config = types.SimpleNamespace(speech=speech)
    backend = get_tts_backend("pocket_tts", config=config, attempted=set())

    assert backend is not None
    assert backend._default_language == "english_18m_refl_2026-10"
    assert backend._temp == 0.45
    assert backend._sampler_decode_steps == 2
    assert backend._quantize is True
    assert backend._eos_threshold == -0.5
    assert backend._noise_clamp is None
    assert backend._frames_after_eos == 6
    assert backend._max_chunk_tokens == 120
