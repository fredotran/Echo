"""``jarvis hydro`` — hands-free always-on voice assistant.

Runs the wake-word voice loop in the foreground: say the assistant's name,
speak, and hear the reply. Everything (wake word, transcription, inference,
synthesis) runs on the local machine.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import click
from rich.console import Console

from openjarvis.cli._banner import print_banner
from openjarvis.core.config import load_config

logger = logging.getLogger(__name__)


def _start_voice_overlay(
    port: int, console: Console, *, debug: bool = False, tasks: bool = False
) -> subprocess.Popen | None:
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        console.print(
            "[yellow]No graphical display; continuing without the Hydro "
            "overlay.[/yellow]"
        )
        return None

    executable = shutil.which("hydro-overlay")
    if executable is None:
        name = "hydro-overlay.exe" if os.name == "nt" else "hydro-overlay"
        local = (
            Path(__file__).resolve().parents[3]
            / "frontend"
            / "hydro-overlay"
            / "target"
            / "release"
            / name
        )
        if local.is_file():
            executable = str(local)
    if executable is None:
        console.print(
            "[yellow]Hydro overlay not built or not on PATH; continuing without it. "
            "See docs/user-guide/voice-assistant.md.[/yellow]"
        )
        return None
    try:
        command = [executable, "--port", str(port)]
        if debug:
            command.append("--debug")
        if tasks:
            command.append("--tasks")
        return subprocess.Popen(command)
    except OSError as exc:
        console.print(f"[yellow]Cannot start Hydro overlay: {exc}[/yellow]")
        return None


def _stop_voice_overlay(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    except OSError:
        logger.warning("Could not stop the Hydro overlay process", exc_info=True)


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


def _prime_llm_cache(system: object) -> None:
    """Run one trivial turn through the real ask path to warm the first request.

    Server engines (llama.cpp/ik_llama) keep weights resident but start with
    a cold prompt cache: the first voice turn pays the full prompt eval of
    the system prompt (persona files, memory, tool schemas) — several
    thousand tokens, several seconds. Replaying the exact same message
    structure (same agent, same system prompt, same tools) with a one-token
    budget primes the server's slot cache, so the first real turn is a
    prefix-cache hit. Retried with backoff: at boot the inference server may
    still be loading its own weights when Hydro starts.
    """
    for attempt in range(6):
        try:
            system.ask("Hello", context=False, max_tokens=1)  # type: ignore[attr-defined]
            logger.info("LLM prompt cache primed (first voice turn will be fast)")
            return
        except Exception:
            logger.debug("LLM prime attempt %d failed", attempt + 1, exc_info=True)
            time.sleep(10)
    logger.debug("LLM prime gave up — first voice turn will pay the cold cost")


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
@click.option("--ui-port", type=click.IntRange(1, 65535), default=None)
@click.option(
    "--no-overlay", is_flag=True, help="Run without the graphical Hydro overlay."
)
@click.option(
    "--debug-overlay",
    is_flag=True,
    help="Also open the debug overlay with live transcripts.",
)
@click.option(
    "--tasks-overlay",
    is_flag=True,
    help="Also open the overlay listing the tasks delegated to Hydro.",
)
def hydro(
    agent_name: str | None,
    check: bool,
    ui_port: int | None,
    no_overlay: bool,
    debug_overlay: bool,
    tasks_overlay: bool,
) -> None:
    """Start Hydro, the hands-free voice assistant (Ctrl+C to stop)."""
    if no_overlay and (debug_overlay or tasks_overlay):
        raise click.UsageError(
            "--debug-overlay and --tasks-overlay cannot be used with --no-overlay."
        )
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
    # Skip the system-level speech backend: resolving it health-checks the
    # STT backend, which for sherpa-onnx loads the recognizer — over a
    # second on the critical path before the microphone starts. Nothing in
    # the voice path consumes system.speech_backend (only the HTTP server
    # routes do), and the channel warms its own copy in the background.
    builder.speech(False)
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

    # The channel resolves its STT backend lazily and warms it in a
    # background thread (see VoiceChannel._start_warmup), so the sherpa
    # recognizer loads in parallel with the first idle moments instead of
    # delaying the microphone.
    channel = VoiceChannel(bus=system.bus, config=config)
    system.wire_channel(channel)

    if voice_cfg.llm_warm:
        threading.Thread(
            target=_prime_llm_cache,
            args=(system,),
            name="voice-prime-llm",
            daemon=True,
        ).start()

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

    from openjarvis.channels.voice_ui import VoiceStatusServer

    ui_server = VoiceStatusServer(channel, ui_port or voice_cfg.ui_port)
    ui_available = ui_server.start()
    if not ui_available:
        console.print("[yellow]Voice overlay endpoint unavailable.[/yellow]")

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
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        if previous_sigterm == signal.SIG_DFL:

            def interrupt_on_terminate(_signum: int, _frame: object) -> None:
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, interrupt_on_terminate)
        else:
            previous_sigterm = None
    overlay = None
    try:
        if ui_available and not no_overlay:
            overlay = _start_voice_overlay(
                ui_server.port, console, debug=debug_overlay, tasks=tasks_overlay
            )
        while True:
            time.sleep(0.5)
            if overlay is not None:
                status = overlay.poll()
                if status is not None:
                    if status != 0:
                        console.print(
                            f"[yellow]Hydro overlay exited with status {status}; "
                            "Hydro is still running.[/yellow]"
                        )
                    overlay = None
            if channel.exit_requested.is_set():
                console.print("\n[dim]Exit phrase heard — shutting down.[/dim]")
                break
    except KeyboardInterrupt:
        console.print("\n[dim]Stopping…[/dim]")
    finally:
        try:
            _stop_voice_overlay(overlay)
            ui_server.stop()
            if announcer is not None:
                announcer.stop()
            if mute_on_exit:
                # Mute before disconnect: the capture stream stays live while
                # threads drain, and the mic should already be dead by then.
                _set_default_source_mute(True)
            channel.disconnect()
            system.close()
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
            _release_instance_lock(lock)


__all__ = ["hydro"]
