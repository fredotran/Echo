import os
import signal

import pytest

from openjarvis.agents import devin_cancel


def test_stop_signals_only_pids_in_verified_scope(tmp_path, monkeypatch):
    task_id = "task-1"
    unit = f"devin-task-{task_id}.scope"
    group = tmp_path / "user.slice" / unit
    group.mkdir(parents=True)
    monkeypatch.setattr(devin_cancel, "_CGROUP_ROOT", tmp_path)
    calls = []

    def scope_state(name):
        assert name == unit
        if calls:
            return {"Id": unit, "LoadState": "loaded", "ActiveState": "inactive"}
        return {
            "Id": unit,
            "LoadState": "loaded",
            "ActiveState": "active",
            "ControlGroup": f"/user.slice/{unit}",
        }

    monkeypatch.setattr(devin_cancel, "_scope_state", scope_state)
    monkeypatch.setattr(
        devin_cancel, "_scope_pids", lambda path: {12345} if not calls else set()
    )
    monkeypatch.setattr(
        devin_cancel, "_signal_scope_pid", lambda pid, group: calls.append((pid, group))
    )
    devin_cancel.stop_devin_scope(task_id)
    assert calls == [(12345, f"/user.slice/{unit}")]


def test_pidfd_signal_refuses_wrong_owner_or_scope(tmp_path, monkeypatch):
    pid = 12345
    proc = tmp_path / str(pid)
    proc.mkdir()
    (proc / "status").write_text(f"Uid:\t{os.geteuid()}\t{os.geteuid()}\n")
    (proc / "cgroup").write_text("0::/expected.scope\n")
    monkeypatch.setattr(devin_cancel, "_PROC_ROOT", tmp_path)
    monkeypatch.setattr(devin_cancel, "_pidfd_open", lambda pid: 99)
    monkeypatch.setattr(os, "close", lambda fd: None)
    sent = []
    monkeypatch.setattr(
        devin_cancel, "_pidfd_terminate", lambda fd: sent.append(fd)
    )
    devin_cancel._signal_scope_pid(pid, "/expected.scope")
    assert sent == [99]
    sent.clear()
    with pytest.raises(RuntimeError, match="left"):
        devin_cancel._signal_scope_pid(pid, "/other.scope")
    (proc / "status").write_text("Uid:\t999999\t999999\n")
    with pytest.raises(RuntimeError, match="owner"):
        devin_cancel._signal_scope_pid(pid, "/expected.scope")
    assert sent == []


def test_stop_refuses_unverified_scope(monkeypatch):
    monkeypatch.setattr(
        devin_cancel, "_scope_state",
        lambda unit: {"Id": "different.scope", "LoadState": "loaded"},
    )
    with pytest.raises(RuntimeError, match="verified"):
        devin_cancel.stop_devin_scope("task-1")


def test_missing_scope_is_not_stopped_while_launch_may_still_start(monkeypatch):
    monkeypatch.setattr(
        devin_cancel,
        "_scope_state",
        lambda unit: {
            "Id": unit, "LoadState": "not-found", "ActiveState": "inactive"
        },
    )
    with pytest.raises(RuntimeError, match="verified"):
        devin_cancel.stop_devin_scope("task-1")
    devin_cancel.stop_devin_scope("task-1", allow_absent=True)


def test_recovery_scope_check_refuses_an_active_or_unverified_scope(monkeypatch):
    monkeypatch.setattr(
        devin_cancel, "_scope_state",
        lambda unit: {"LoadState": "loaded", "ActiveState": "active"},
    )
    with pytest.raises(RuntimeError, match="not confirmed"):
        devin_cancel.verify_devin_scope_stopped("task-1")
    monkeypatch.setattr(
        devin_cancel, "_scope_state",
        lambda unit: {"LoadState": "not-found", "ActiveState": "inactive"},
    )
    devin_cancel.verify_devin_scope_stopped("task-1")


def test_pidfd_libc_fallback_uses_verified_descriptor(monkeypatch):
    calls = []

    class Function:
        def __init__(self, result):
            self.result = result

        def __call__(self, *args):
            calls.append(args)
            return self.result

    class Libc:
        pidfd_open = Function(99)
        pidfd_send_signal = Function(0)

    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(devin_cancel.ctypes, "CDLL", lambda *args, **kwargs: Libc())
    fd = devin_cancel._pidfd_open(12345)
    devin_cancel._pidfd_terminate(fd)
    assert calls == [(12345, 0), (99, signal.SIGTERM, None, 0)]
