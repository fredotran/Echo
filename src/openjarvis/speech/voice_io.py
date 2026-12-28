"""Microphone recording with silence detection and audio playback helpers."""

from __future__ import annotations

import io
import threading
import wave
from pathlib import Path

_SAMPLE_RATE = 16000
_CHANNELS = 1
_CHUNK = 1024
_SILENCE_THRESHOLD = 500  # RMS below this → silence
_SILENCE_SECONDS = 1.5  # seconds of silence before auto-stop
_STARTUP_SILENCE_SECONDS = 5.0  # give up early if speech never begins
_MAX_RECORD_SECONDS = 30  # safety ceiling


def _rms(data: bytes) -> float:
    """Compute RMS amplitude of 16-bit PCM bytes."""
    import struct

    n = len(data) // 2
    if n == 0:
        return 0.0
    shorts = struct.unpack(f"{n}h", data[: n * 2])
    return (sum(s * s for s in shorts) / n) ** 0.5


def record_until_silence(
    *,
    sample_rate: int = _SAMPLE_RATE,
    silence_threshold: int = _SILENCE_THRESHOLD,
    silence_seconds: float = _SILENCE_SECONDS,
    startup_silence_seconds: float = _STARTUP_SILENCE_SECONDS,
    max_seconds: float = _MAX_RECORD_SECONDS,
) -> bytes:
    """Record from the default microphone until silence is detected.

    Returns raw WAV bytes (16-bit mono).
    Raises RuntimeError if sounddevice is not installed.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise RuntimeError(
            "sounddevice is required for voice input. "
            "Install with: pip install sounddevice"
        )

    chunks_per_second = sample_rate / _CHUNK
    silence_chunks = int(silence_seconds * chunks_per_second)
    startup_silence_chunks = max(1, int(startup_silence_seconds * chunks_per_second))
    max_chunks = int(max_seconds * chunks_per_second)

    frames: list[bytes] = []
    silence_count = 0
    has_speech = False

    with sd.RawInputStream(
        samplerate=sample_rate,
        channels=_CHANNELS,
        dtype="int16",
        blocksize=_CHUNK,
    ) as stream:
        for _ in range(max_chunks):
            raw, _ = stream.read(_CHUNK)
            data = bytes(raw)
            frames.append(data)

            amplitude = _rms(data)
            if amplitude > silence_threshold:
                has_speech = True
                silence_count = 0
            elif not has_speech and len(frames) >= startup_silence_chunks:
                break
            elif has_speech:
                silence_count += 1
                if silence_count >= silence_chunks:
                    break

    return _frames_to_wav(frames, sample_rate)


def _frames_to_wav(frames: list[bytes], sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(frames))
    return buf.getvalue()


def play_audio_file(path: str | Path) -> None:
    """Decode and play an audio file using its own sample rate.

    Decode errors propagate. Encoded or corrupt file bytes must never be
    interpreted as raw PCM, unlike the raw-audio fallback in ``play_wav``.
    """
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError:
        raise RuntimeError(
            "sounddevice and soundfile are required for audio playback. "
            "Install with: pip install 'openjarvis[speech]'"
        ) from None

    data, sample_rate = sf.read(str(path), dtype="float32")
    try:
        sd.play(data, sample_rate)
        sd.wait()
    finally:
        sd.stop()


def decode_wav(audio: bytes, sample_rate: int = 24000):
    """Decode WAV bytes to float32 mono PCM.

    Returns ``(sample_rate, data)``. When the bytes are not a valid WAV file
    they are treated as raw 16-bit mono PCM at *sample_rate* — the same
    fallback ``play_wav`` has always used.
    """
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        raise RuntimeError(
            "numpy and soundfile are required for audio playback. "
            "Install with: pip install 'openjarvis[speech]'"
        ) from None

    buf = io.BytesIO(audio)
    try:
        data, sr = sf.read(buf, dtype="float32")
    except Exception:
        # Fall back: treat as raw PCM
        import struct

        n = len(audio) // 2
        data = (
            np.array(struct.unpack(f"{n}h", audio[: n * 2]), dtype="float32") / 32768.0
        )
        sr = sample_rate

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return sr, np.ascontiguousarray(data.reshape(-1))


def pitch_shift(samples, semitones: float, sample_rate: int):
    """Shift float32 mono PCM by *semitones* — negative goes deeper.

    Resampling to ``N / 2**(semitones/12)`` samples moves the pitch by that
    factor while stretching the duration by its inverse; a WSOLA pass then
    compresses the audio back to (roughly) its original length without
    touching pitch, so only the register changes. If WSOLA is unavailable
    the stretched audio is returned — lower *and* slightly longer.
    """
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0 or abs(float(semitones)) < 1e-3:
        return x
    factor = 2.0 ** (float(semitones) / 12.0)
    n_out = max(1, int(round(x.size / factor)))
    positions = np.linspace(0.0, x.size - 1.0, num=n_out)
    shifted = np.interp(positions, np.arange(x.size), x).astype(np.float32)
    try:
        from openjarvis.speech.pocket_tts import _wsola_time_stretch

        return _wsola_time_stretch(shifted, 1.0 / factor, sample_rate)
    except Exception:
        return shifted


def play_wav(
    audio: bytes,
    sample_rate: int = 24000,
    device: str | None = None,
    *,
    abort_event: threading.Event | None = None,
) -> None:
    """Play raw WAV bytes through the output device.

    If the bytes are a valid WAV file, sample rate is read from the header;
    otherwise ``sample_rate`` is used as a fallback. ``device`` is a
    sounddevice output device name or index; ``None`` uses the default.

    When ``abort_event`` (a :class:`threading.Event`) is given, playback goes
    through a chunked ``OutputStream`` that stops writing as soon as the event
    is set and discards the buffered tail on close — this is what lets the
    voice channel cut a reply short on a barge-in. Without it the historical
    ``sd.play``/``sd.wait`` path is used, which cannot be interrupted.
    """
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        raise RuntimeError(
            "sounddevice, numpy, and soundfile are required for voice output. "
            "Install with: pip install sounddevice numpy soundfile"
        )

    sr, data = decode_wav(audio, sample_rate)
    if abort_event is None:
        sd.play(data, sr, device=device)
        sd.wait()
        return

    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return

    # ~100 ms per write keeps the abort check frequent without thrashing
    # PortAudio; a blocked write returns long before the chunk is consumed.
    chunk = max(1, int(sr * 0.1))
    with sd.OutputStream(
        samplerate=sr,
        channels=1,
        dtype="float32",
        device=device,
    ) as out:
        try:
            # Prime the fresh stream with ~50 ms of silence: opening a new
            # PortAudio stream can emit a start pop on some drivers right as
            # the first real samples play — absorb it under silence instead.
            out.write(np.zeros(int(sr * 0.05), dtype="float32"))
            for offset in range(0, data.size, chunk):
                if abort_event.is_set():
                    break
                out.write(data[offset : offset + chunk])
        finally:
            if abort_event.is_set():
                # __exit__ stops (drains) before closing; abort discards the
                # buffered tail so the interruption is actually immediate.
                try:
                    out.abort()
                except Exception:
                    pass


__all__ = [
    "decode_wav",
    "pitch_shift",
    "play_audio_file",
    "play_wav",
    "record_until_silence",
]
