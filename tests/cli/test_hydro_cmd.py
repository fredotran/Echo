"""Tests for the ``jarvis hydro`` CLI command."""

from __future__ import annotations

import signal
from unittest import mock

import pytest
from click.testing import CliRunner
from rich.console import Console

from openjarvis.channels._stubs import ChannelStatus
from openjarvis.cli import cli
from openjarvis.cli.hydro_cmd import _start_voice_overlay, _stop_voice_overlay
from openjarvis.core.config import JarvisConfig


def _config_with_wake_model(path: str) -> JarvisConfig:
    config = JarvisConfig()
    config.channel.voice.wake_model_path = path
    return config


def test_hydro_help():
    result = CliRunner().invoke(cli, ["hydro", "--help"])
    assert result.exit_code == 0
    assert "hands-free" in result.output


def test_hydro_exits_without_wake_model():
    config = _config_with_wake_model("")
    with mock.patch("openjarvis.cli.hydro_cmd.load_config", return_value=config):
        result = CliRunner().invoke(cli, ["hydro"])
    assert result.exit_code == 1
    assert "wake word model" in result.output
    assert "wake_model_path" in result.output


def test_hydro_check_reports_each_dependency():
    config = _config_with_wake_model("")
    with mock.patch("openjarvis.cli.hydro_cmd.load_config", return_value=config):
        result = CliRunner().invoke(cli, ["hydro", "--check"])
    assert "Wake word" in result.output
    assert "Speech-to-text" in result.output
    assert "Text-to-speech" in result.output
    assert "Microphone" in result.output


@pytest.mark.parametrize(
    ("args", "ui_available", "starts_overlay", "terminate"),
    [
        ([], True, True, False),
        (["--no-overlay"], True, False, False),
        ([], False, False, False),
        ([], True, True, True),
        (["--debug-overlay"], True, True, False),
        (["--tasks-overlay"], True, True, False),
    ],
)
def test_hydro_overlay_lifecycle(args, ui_available, starts_overlay, terminate):
    channel = mock.Mock()
    channel.status.return_value = ChannelStatus.CONNECTED
    channel.exit_requested.is_set.return_value = True
    server = mock.Mock()
    server.port = 8017
    server.start.return_value = ui_available
    child = mock.Mock()
    child.poll.return_value = None

    original_sigterm = signal.getsignal(signal.SIGTERM)
    with (
        mock.patch(
            "openjarvis.cli.hydro_cmd.load_config",
            return_value=_config_with_wake_model("model"),
        ),
        mock.patch(
            "openjarvis.cli.hydro_cmd._acquire_instance_lock",
            return_value=mock.sentinel.lock,
        ),
        mock.patch("openjarvis.cli.hydro_cmd._release_instance_lock") as release,
        mock.patch("openjarvis.cli.hydro_cmd.print_banner"),
        mock.patch("openjarvis.cli.hydro_cmd.time.sleep") as sleep,
        mock.patch("openjarvis.system.SystemBuilder") as builder,
        mock.patch("openjarvis.channels.voice.VoiceChannel", return_value=channel),
        mock.patch(
            "openjarvis.channels.voice_ui.VoiceStatusServer", return_value=server
        ),
        mock.patch(
            "openjarvis.cli.hydro_cmd._start_voice_overlay", return_value=child
        ) as start,
    ):
        builder.return_value.build.return_value = mock.Mock()
        if terminate:
            sleep.side_effect = lambda _: signal.raise_signal(signal.SIGTERM)
        result = CliRunner().invoke(cli, ["hydro", *args])

    assert result.exit_code == 0, result.output
    assert signal.getsignal(signal.SIGTERM) == original_sigterm
    if starts_overlay:
        start.assert_called_once_with(
            8017,
            mock.ANY,
            debug="--debug-overlay" in args,
            tasks="--tasks-overlay" in args,
        )
        child.terminate.assert_called_once()
        child.wait.assert_called_once_with(timeout=3)
    else:
        start.assert_not_called()
        child.terminate.assert_not_called()
    server.stop.assert_called_once()
    release.assert_called_once_with(mock.sentinel.lock)


def test_overlay_start_failure_is_nonfatal(monkeypatch, capsys):
    monkeypatch.setenv("DISPLAY", ":test")
    with (
        mock.patch(
            "openjarvis.cli.hydro_cmd.shutil.which", return_value="/test/hydro-overlay"
        ),
        mock.patch(
            "openjarvis.cli.hydro_cmd.subprocess.Popen",
            side_effect=OSError("cannot launch"),
        ),
    ):
        assert _start_voice_overlay(8017, Console()) is None
    assert "cannot launch" in capsys.readouterr().out


def test_overlay_start_passes_actual_port(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":test")
    with (
        mock.patch(
            "openjarvis.cli.hydro_cmd.shutil.which", return_value="/test/hydro-overlay"
        ),
        mock.patch("openjarvis.cli.hydro_cmd.subprocess.Popen") as popen,
    ):
        assert _start_voice_overlay(8017, Console()) is popen.return_value
        popen.assert_called_once_with(["/test/hydro-overlay", "--port", "8017"])
        _start_voice_overlay(8017, Console(), debug=True)
        assert popen.call_args.args[0][-1] == "--debug"


def test_overlay_no_display_is_nonfatal(monkeypatch, capsys):
    monkeypatch.setattr("openjarvis.cli.hydro_cmd.sys.platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with mock.patch("openjarvis.cli.hydro_cmd.subprocess.Popen") as popen:
        assert _start_voice_overlay(8017, Console()) is None
    popen.assert_not_called()
    assert "No graphical display" in capsys.readouterr().out


def test_overlay_stop_kills_only_owned_child_after_timeout():
    child = mock.Mock()
    child.poll.return_value = None
    from subprocess import TimeoutExpired

    child.wait.side_effect = [TimeoutExpired("hydro-overlay", 3), 0]
    _stop_voice_overlay(child)
    child.terminate.assert_called_once()
    child.kill.assert_called_once()
    assert child.wait.call_count == 2


def test_overlay_stop_does_not_signal_finished_child():
    child = mock.Mock()
    child.poll.return_value = 0
    _stop_voice_overlay(child)
    child.terminate.assert_not_called()
