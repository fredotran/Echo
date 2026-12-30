"""Stop only processes proven to belong to one linked Devin scope."""

from __future__ import annotations

import ctypes
import os
import re
import signal
import subprocess
import time
from pathlib import Path

_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_ROOT = Path("/proc")
_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _libc_pidfd_call(name: str, *args: int | None) -> int:
    try:
        function = getattr(ctypes.CDLL(None, use_errno=True), name)
    except AttributeError as exc:
        raise RuntimeError("Safe process signalling is unavailable") from exc
    function.argtypes = (
        [ctypes.c_int, ctypes.c_uint]
        if name == "pidfd_open"
        else [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    )
    function.restype = ctypes.c_int
    result = function(*args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def _pidfd_open(pid: int) -> int:
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _libc_pidfd_call("pidfd_open", pid, 0)


def _pidfd_terminate(fd: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    else:
        _libc_pidfd_call("pidfd_send_signal", fd, signal.SIGTERM, None, 0)


def _scope_state(unit: str) -> dict[str, str]:
    result = subprocess.run(
        [
            "systemctl", "--user", "show",
            "--property=Id", "--property=LoadState",
            "--property=ActiveState", "--property=ControlGroup", unit,
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Cannot inspect the linked Devin scope")
    values = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    if values.get("Id") != unit:
        raise RuntimeError("The linked Devin scope could not be verified")
    return values


def _scope_pids(group: Path) -> set[int]:
    if not group.exists():
        return set()
    pids: set[int] = set()
    for directory, _, files in os.walk(group, followlinks=False):
        if "cgroup.procs" in files:
            pids.update(int(line) for line in (Path(directory) / "cgroup.procs")
                        .read_text().splitlines())
    return pids


def _signal_scope_pid(pid: int, control_group: str) -> None:
    if pid <= 1 or pid == os.getpid():
        raise RuntimeError("Refusing to signal an invalid scope process")
    try:
        fd = _pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        proc = _PROC_ROOT / str(pid)
        try:
            status = (proc / "status").read_text()
            membership = (proc / "cgroup").read_text().splitlines()
        except FileNotFoundError:
            return
        uid_line = next(
            (line for line in status.splitlines() if line.startswith("Uid:")), ""
        )
        uid_fields = uid_line.split()
        if len(uid_fields) < 3 or int(uid_fields[2]) != os.geteuid():
            raise RuntimeError("A Devin scope process has an unexpected owner")
        allowed = control_group.rstrip("/")
        if not any(
            (path == allowed or path.startswith(allowed + "/"))
            for entry in membership
            if (path := entry.partition("::")[2])
        ):
            raise RuntimeError("A process left the verified Devin scope")
        try:
            _pidfd_terminate(fd)
        except ProcessLookupError:
            pass
    finally:
        os.close(fd)


def verify_devin_scope_stopped(task_id: str) -> None:
    """Verify that systemd reports no active scope or remaining cgroup."""
    if not _ID.fullmatch(task_id):
        raise ValueError("Invalid Devin task id")
    state = _scope_state(f"devin-task-{task_id}.scope")
    if (
        state.get("LoadState") not in ("loaded", "not-found")
        or state.get("ActiveState") not in ("inactive", "failed")
        or state.get("ControlGroup", "")
    ):
        raise RuntimeError("The linked Devin scope is not confirmed stopped")


def stop_devin_scope(task_id: str, *, allow_absent: bool = False) -> None:
    """Request SIGTERM and return only after the verified scope has stopped."""
    if not _ID.fullmatch(task_id):
        raise ValueError("Invalid Devin task id")
    unit = f"devin-task-{task_id}.scope"
    state = _scope_state(unit)
    control_group = state.get("ControlGroup", "")
    if (
        allow_absent
        and state.get("LoadState") in ("loaded", "not-found")
        and state.get("ActiveState") in ("inactive", "failed")
        and not control_group
    ):
        return
    if (
        state.get("LoadState") != "loaded"
        or state.get("ActiveState") not in ("active", "activating")
        or not control_group.startswith("/")
        or Path(control_group).name != unit
    ):
        raise RuntimeError("The active Devin scope could not be verified")
    root = _CGROUP_ROOT.resolve()
    group = (root / control_group.lstrip("/")).resolve()
    if not group.is_relative_to(root) or not group.is_dir():
        raise RuntimeError("The Devin control group could not be verified")

    for pid in _scope_pids(group):
        _signal_scope_pid(pid, control_group)

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not _scope_pids(group):
            current = _scope_state(unit)
            if current.get("ActiveState") in ("inactive", "failed") or (
                current.get("LoadState") == "not-found"
            ):
                return
        time.sleep(0.1)
    raise RuntimeError("Devin has not stopped; cancellation remains pending")
