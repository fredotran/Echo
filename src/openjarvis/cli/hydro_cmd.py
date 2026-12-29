"""``jarvis hydro`` — hands-free always-on voice assistant.

Runs the wake-word voice loop in the foreground: say the assistant's name,
speak, and hear the reply. Everything (wake word, transcription, inference,
synthesis) runs on the local machine.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import click
from rich.console import Console

from openjarvis.cli._banner import print_banner
from openjarvis.core.config import load_config

logger = logging.getLogger(__name__)


def _set_default_source_mute(muted: bool) -> None:
    """Mute or unmute the OS default audio source via ``wpctl``.

    Best-effort: a missing wpctl or a failing call is only logged — the
    voice channel itself does not depend on the source's mute state.
    """
    if shutil.which("wpctl") is None:
        return
    try:
        subprocess.run(
            ["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "1" if muted else "0"],
            check=False,
            capture_output=True,
            timeout=5,
        )
    except Exception:
        logger.debug("wpctl source mute toggle failed", exc_info=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_hydro_process(pid: int) -> bool:
    """Best-effort check that *pid* is a ``jarvis hydro`` process.

    Guards against PID reuse: a stale lockfile whose PID was recycled by
    an unrelated process must not block a new instance. Without /proc
    (non-Linux) the command line cannot be inspected — trust the PID.
    """
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.exists():
        return True
    try:
        args = cmdline.read_bytes().split(b"\0")
    except OSError:
        return False
    return b"hydro" in args


def _acquire_instance_lock(console: Console) -> Path | None:
    """Take the single-instance lock, or report the running instance.

    Returns the lock path on success (the caller releases it on exit),
    ``None`` when another live ``jarvis hydro`` already holds it.
    """
    lock = Path.home() / ".openjarvis" / "hydro.lock"
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pass
    except OSError as exc:
        console.print(f"[red]Cannot create instance lock {lock}: {exc}[/red]")
        return None
    else:
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()}\n")
        return lock

    try:
        pid = int(lock.read_text().strip())
    except (OSError, ValueError):
        pid = -1
    if pid > 0 and _pid_alive(pid) and _is_hydro_process(pid):
        console.print(
            f"[red]Hydro is already running (pid {pid}).[/red]\n"
            "Stop it first, or delete "
            f"[dim]{lock}[/dim] if that process is gone."
        )
        return None

    # Stale lock (dead or recycled PID) — take it over.
    try:
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        console.print(f"[red]Cannot take over stale instance lock {lock}.[/red]")
        return None
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{os.getpid()}\n")
    return lock


def _release_instance_lock(lock: Path | None) -> None:
    """Remove the lock file, but only if this process still owns it."""
    if lock is None:
        return
    try:
        if int(lock.read_text().strip()) == os.getpid():
            lock.unlink()
    except (OSError, ValueError):
        pass


def _check_dependencies(console: Console) -> bool:
    """Report the health of every voice dependency. Returns True if all pass."""
    config = load_config()
    voice_cfg = config.channel.voice
    rows = []

    # Wake word model
    wake_ok = False
    wake_detail = ""
    try:
        import openjarvis.speech  # noqa: F401 — trigger registration
        from openjarvis.core.registry import WakeWordRegistry

        if WakeWordRegistry.contains(voice_cfg.wake_backend):
            backend = WakeWordRegistry.create(
                voice_cfg.wake_backend,
                model_path=voice_cfg.wake_model_path,
                threshold=voice_cfg.wake_threshold,
            )
            wake_ok = backend.health()
            if not wake_ok:
                wake_detail = getattr(backend, "_last_error", "") or "unhealthy"
        else:
            wake_detail = f"unknown backend {voice_cfg.wake_backend!r}"
    except Exception as exc:
        wake_detail = str(exc)
    rows.append(("Wake word", wake_ok, wake_detail or voice_cfg.wake_model_path))

    # Speech-to-text
    stt_ok = False
    stt_detail = ""
    try:
        from openjarvis.speech._discovery import get_speech_backend

        stt = get_speech_backend(config)
        stt_ok = stt is not None and stt.health()
        stt_detail = getattr(stt, "backend_id", "") if stt else "no backend available"
    except Exception as exc:
        stt_detail = str(exc)
    rows.append(("Speech-to-text", stt_ok, stt_detail))

    # Text-to-speech
    tts_ok = False
    tts_detail = ""
    try:
        from openjarvis.speech._tts_discovery import get_tts_backend, voice_preferences

        preferred, voice_id, _ = voice_preferences(config)
        tts = get_tts_backend(preferred, config=config, attempted=set())
        tts_ok = tts is not None
        if tts:
            tts_detail = f"{getattr(tts, 'backend_id', '?')} ({voice_id})"
        else:
            tts_detail = "no backend available"
    except Exception as exc:
        tts_detail = str(exc)
    rows.append(("Text-to-speech", tts_ok, tts_detail))

    # Microphone
    mic_ok = False
    mic_detail = ""
    try:
        import sounddevice as sd

        sd.check_input_settings(samplerate=16000, channels=1, dtype="int16")
        mic_ok = True
        mic_detail = str(sd.query_devices(kind="input")["name"])
    except Exception as exc:
        mic_detail = str(exc)
    rows.append(("Microphone", mic_ok, mic_detail))

    for name, ok, detail in rows:
        icon = "[green]OK[/green]" if ok else "[red]FAIL[/red]"
        console.print(f"  {icon}  {name:<16} [dim]{detail}[/dim]")
    return all(ok for _, ok, _ in rows)


@click.command("hydro")
@click.option(
    "--agent",
    "agent_name",
    default=None,
    help="Agent handling voice turns (default: channel.default_agent config).",
)
@click.option(
    "--check",
    is_flag=True,
    default=False,
    help="Verify wake word/STT/TTS/microphone health and exit.",
)
def hydro(agent_name: str | None, check: bool) -> None:
    """Start Hydro, the hands-free voice assistant (Ctrl+C to stop)."""
    console = Console()
    config = load_config()
    voice_cfg = config.channel.voice

    if check:
        console.print("[bold]Voice dependency check[/bold]")
        healthy = _check_dependencies(console)
        raise SystemExit(0 if healthy else 1)

    lock = _acquire_instance_lock(console)
    if lock is None:
        raise SystemExit(1)

    print_banner()
    if not voice_cfg.wake_model_path:
        _release_instance_lock(lock)
        console.print(
            "[red]No wake word model configured.[/red]\n"
            "Train one for "
            f"{voice_cfg.assistant_name!r} with the livekit-wakeword CLI, then set:\n\n"
            "  [channel.voice]\n"
            '  wake_model_path = "~/.openjarvis/wake_words/hydro.onnx"\n\n'
            "See docs/user-guide/voice-assistant.md for the training steps."
        )
        raise SystemExit(1)

    from openjarvis.channels.voice import VoiceChannel
    from openjarvis.system import SystemBuilder

    builder = SystemBuilder(config)
    effective_agent = agent_name or config.channel.default_agent or ""
    if effective_agent:
        builder.agent(effective_agent)

    console.print("[dim]Loading inference engine and agent…[/dim]")
    try:
        system = builder.build()
    except Exception as exc:
        _release_instance_lock(lock)
        console.print(f"[red]Failed to build the system: {exc}[/red]")
        raise SystemExit(1) from None

    channel = VoiceChannel(bus=system.bus, config=config)
    system.wire_channel(channel)

    console.print("[dim]Starting the microphone…[/dim]")
    channel.connect()
    from openjarvis.channels._stubs import ChannelStatus

    if channel.status() != ChannelStatus.CONNECTED:
        _release_instance_lock(lock)
        console.print(
            "[red]Voice channel failed to start.[/red] "
            "Run `jarvis hydro --check` for diagnostics."
        )
        channel.disconnect()
        system.close()
        raise SystemExit(1)

    # Localhost announce endpoint: external watchers POST text and Hydro
    # speaks it verbatim (no LLM). Never fatal — a busy port must not
    # keep the voice assistant down.
    announcer = None
    announce_port = int(getattr(voice_cfg, "announce_port", 0) or 0)
    if announce_port > 0:
        from openjarvis.channels.voice_announce import VoiceAnnouncer

        announcer = VoiceAnnouncer(
            channel,
            port=announce_port,
            token=str(getattr(voice_cfg, "announce_token", "") or ""),
        )
        if not announcer.start():
            announcer = None
            console.print(
                f"[yellow]Announce endpoint unavailable on port {announce_port} "
                "— continuing without it.[/yellow]"
            )

    # Paired with the shutdown mute below: Hydro cannot hear through a
    # muted source, so each successful start restores the mic first.
    mute_on_exit = bool(getattr(voice_cfg, "mute_mic_on_exit", False))
    if mute_on_exit:
        _set_default_source_mute(False)

    console.print(
        f"[bold green]Hydro is listening.[/bold green] "
        f"Say [bold]{voice_cfg.assistant_name}[/bold] followed by your request. "
        "[dim]Ctrl+C to stop.[/dim]"
    )
    try:
        while True:
            time.sleep(0.5)
            if channel.exit_requested.is_set():
                console.print("\n[dim]Exit phrase heard — shutting down.[/dim]")
                break
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping…[/dim]")
    finally:
        try:
            if announcer is not None:
                announcer.stop()
            if mute_on_exit:
                # Mute before disconnect: the capture stream stays live while
                # threads drain, and the mic should already be dead by then.
                _set_default_source_mute(True)
            channel.disconnect()
            system.close()
        finally:
            _release_instance_lock(lock)


__all__ = ["hydro"]
