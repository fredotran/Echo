"""Persistent, individually claimed tasks for Hydro's Coder delegation."""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS coder_queue (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    agent_id TEXT NOT NULL REFERENCES managed_agents(id),
    request_key TEXT,
    description TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'cancel_requested', 'prepared',
                   'completed', 'failed', 'cancelled', 'interrupted')
    ),
    claim_token TEXT,
    owner_pid INTEGER,
    owner_start TEXT,
    result TEXT NOT NULL DEFAULT '',
    devin_task_id TEXT,
    auto_launch_devin INTEGER NOT NULL DEFAULT 0,
    devin_launching INTEGER NOT NULL DEFAULT 0,
    devin_launch_uncertain INTEGER NOT NULL DEFAULT 0,
    devin_launch_owner_pid INTEGER,
    devin_launch_owner_start TEXT,
    devin_cancel_requested INTEGER NOT NULL DEFAULT 0,
    cancel_error TEXT NOT NULL DEFAULT '',
    delete_requested INTEGER NOT NULL DEFAULT 0,
    deleted_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (agent_id, request_key)
);
CREATE UNIQUE INDEX IF NOT EXISTS coder_queue_one_active
ON coder_queue(agent_id)
WHERE status IN ('running', 'cancel_requested', 'interrupted');
CREATE TRIGGER IF NOT EXISTS coder_queue_guard_tick
BEFORE UPDATE OF status ON managed_agents
WHEN NEW.status = 'running' AND EXISTS (
    SELECT 1 FROM coder_queue
    WHERE agent_id = NEW.id
      AND status IN ('running', 'cancel_requested', 'interrupted')
)
BEGIN
    SELECT RAISE(ABORT, 'Coder task already owns the agent');
END;
"""

_FINISHED = frozenset({"prepared", "completed", "failed", "cancelled"})


def coder_task_status(task: dict) -> tuple[str, str]:
    """Describe queue and linked Devin state consistently for voice and UI."""
    status = task["status"]
    detail = ""
    devin_id = task["devin_task_id"]
    if task["devin_cancel_requested"] or status == "cancel_requested":
        status = "cancel_requested"
    elif task["devin_launch_uncertain"]:
        status, detail = "interrupted", "Devin launch outcome is uncertain"
    elif task["devin_launching"]:
        status, detail = "waiting", "Launching Devin"
    elif task["auto_launch_devin"] and status == "prepared":
        status, detail = "waiting", "Preparing Agent Devin launch"
    elif devin_id and status == "prepared":
        from openjarvis.tools.devin_launch import _read_meta, _task_dir, live_status

        directory = _task_dir(devin_id)
        if directory is None or _read_meta(directory).get("id") != devin_id:
            status, detail = "interrupted", "Devin task could not be verified"
        else:
            state = live_status(directory)
            status = {
                "running": "running", "done": "completed", "failed": "failed",
                "prepared": "prepared",
            }.get(state, "interrupted")
            detail = f"Devin {devin_id}: {state}"
    if task["delete_requested"]:
        detail = f"{detail}; deletion pending" if detail else "Deletion pending"
    if task["cancel_error"]:
        detail = f"Cancellation error: {task['cancel_error']}"
    return status, detail


def _process_start(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    fields = text.rsplit(")", 1)[-1].split()
    if len(fields) <= 19 or fields[0] == "Z":
        return None
    return fields[19]


class CoderQueue:
    """SQLite-backed FIFO with atomic claims and cooperative cancellation.

    An interrupted claim remains active until explicitly resolved: a new
    process cannot assume the old worker or its external effects have stopped.
    """

    def __init__(self, db_path: str) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        with self._transaction() as conn:
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(coder_queue)")
            }
            for name, declaration in (
                ("result", "TEXT NOT NULL DEFAULT ''"),
                ("owner_pid", "INTEGER"),
                ("owner_start", "TEXT"),
                ("devin_task_id", "TEXT"),
                ("auto_launch_devin", "INTEGER NOT NULL DEFAULT 0"),
                ("devin_launching", "INTEGER NOT NULL DEFAULT 0"),
                ("devin_launch_uncertain", "INTEGER NOT NULL DEFAULT 0"),
                ("devin_launch_owner_pid", "INTEGER"),
                ("devin_launch_owner_start", "TEXT"),
                ("devin_cancel_requested", "INTEGER NOT NULL DEFAULT 0"),
                ("cancel_error", "TEXT NOT NULL DEFAULT ''"),
                ("delete_requested", "INTEGER NOT NULL DEFAULT 0"),
                ("deleted_at", "REAL"),
            ):
                if name not in columns:
                    conn.execute(
                        f"ALTER TABLE coder_queue ADD COLUMN {name} {declaration}"
                    )
            conn.execute("DROP TRIGGER IF EXISTS coder_queue_guard_tick")
            conn.execute(
                "CREATE TRIGGER coder_queue_guard_tick "
                "BEFORE UPDATE OF status ON managed_agents "
                "WHEN NEW.status = 'running' AND EXISTS ("
                "SELECT 1 FROM coder_queue WHERE agent_id = NEW.id AND "
                "(status IN ('running', 'cancel_requested', 'interrupted') "
                "OR devin_launch_uncertain = 1 OR devin_launching = 1 "
                "OR (status = 'prepared' AND auto_launch_devin = 1))) "
                "BEGIN SELECT RAISE(ABORT, 'Coder task already owns the agent'); END"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    @staticmethod
    def _get(conn: sqlite3.Connection, task_id: str) -> dict | None:
        row = conn.execute(
            "SELECT * FROM coder_queue WHERE id = ?", (task_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get(self, task_id: str) -> dict | None:
        with self._lock:
            return self._get(self._conn, task_id)

    def list(self, agent_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM coder_queue WHERE agent_id = ? "
                "AND deleted_at IS NULL ORDER BY sequence",
                (agent_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def enqueue(
        self, agent_id: str, description: str, *, request_key: str | None = None,
        auto_launch_devin: bool = False,
    ) -> dict:
        description = description.strip()
        if not description:
            raise ValueError("A task description is required")
        if request_key is not None and not request_key.strip():
            raise ValueError("The request key must not be empty")
        with self._transaction() as conn:
            if request_key is not None:
                existing = conn.execute(
                    "SELECT * FROM coder_queue WHERE agent_id = ? AND request_key = ?",
                    (agent_id, request_key),
                ).fetchone()
                if existing is not None:
                    if existing["description"] != description:
                        raise ValueError("Request key already belongs to another task")
                    return dict(existing)
            task_id = uuid.uuid4().hex
            now = time.time()
            conn.execute(
                "INSERT INTO coder_queue "
                "(id, agent_id, request_key, description, status, "
                "auto_launch_devin, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'queued', ?, ?, ?)",
                (
                    task_id, agent_id, request_key, description,
                    int(auto_launch_devin), now, now,
                ),
            )
            task = self._get(conn, task_id)
            assert task is not None
            return task

    def claim_next(self, agent_id: str) -> dict | None:
        owner_pid = os.getpid()
        owner_start = _process_start(owner_pid)
        if owner_start is None:
            raise RuntimeError("Cannot verify the Coder worker identity")
        with self._transaction() as conn:
            active = conn.execute(
                "SELECT 1 FROM coder_queue WHERE agent_id = ? "
                "AND (status IN ('running', 'cancel_requested', 'interrupted') "
                "OR devin_launch_uncertain = 1 OR devin_launching = 1 "
                "OR (status = 'prepared' AND auto_launch_devin = 1))",
                (agent_id,),
            ).fetchone()
            if active is not None:
                return None
            row = conn.execute(
                "SELECT id FROM coder_queue WHERE agent_id = ? AND status = 'queued' "
                "ORDER BY sequence LIMIT 1",
                (agent_id,),
            ).fetchone()
            if row is None:
                return None
            now = time.time()
            acquired = conn.execute(
                "UPDATE managed_agents SET status = 'running', updated_at = ? "
                "WHERE id = ? AND status IN ('idle', 'error')",
                (now, agent_id),
            )
            if not acquired.rowcount:
                return None
            conn.execute(
                "UPDATE coder_queue SET status = 'running', claim_token = ?, "
                "owner_pid = ?, owner_start = ?, updated_at = ? WHERE id = ?",
                (uuid.uuid4().hex, owner_pid, owner_start, now, row["id"]),
            )
            return self._get(conn, row["id"])

    def reconcile(self, agent_id: str) -> None:
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM coder_queue WHERE agent_id = ? "
                "AND status IN ('running', 'cancel_requested')",
                (agent_id,),
            ).fetchall()
            for row in rows:
                try:
                    alive = (
                        row["owner_pid"]
                        and row["owner_start"]
                        and _process_start(row["owner_pid"]) == row["owner_start"]
                    )
                except OSError:
                    alive = False
                if not alive:
                    conn.execute(
                        "UPDATE coder_queue SET status = 'interrupted', result = ?, "
                        "updated_at = ? WHERE id = ?",
                        (
                            "Worker state is uncertain after restart",
                            time.time(),
                            row["id"],
                        ),
                    )
            for row in conn.execute(
                "SELECT * FROM coder_queue WHERE agent_id = ? AND devin_launching = 1",
                (agent_id,),
            ).fetchall():
                pid = row["devin_launch_owner_pid"]
                started = row["devin_launch_owner_start"]
                if pid and started and _process_start(pid) != started:
                    conn.execute(
                        "UPDATE coder_queue SET devin_launch_uncertain = 1, "
                        "updated_at = ? WHERE id = ?",
                        (time.time(), row["id"]),
                    )
            for row in conn.execute(
                "SELECT * FROM coder_queue WHERE agent_id = ? AND status = 'prepared' "
                "AND auto_launch_devin = 1 AND devin_launching = 0",
                (agent_id,),
            ).fetchall():
                pid, started = row["owner_pid"], row["owner_start"]
                try:
                    alive = pid and started and _process_start(pid) == started
                except OSError:
                    alive = False
                if not alive:
                    conn.execute(
                        "UPDATE coder_queue SET devin_launch_uncertain = 1, "
                        "auto_launch_devin = 0, result = ?, updated_at = ? "
                        "WHERE id = ?",
                        (
                            "Agent Devin launch was interrupted before its outcome "
                            "could be verified",
                            time.time(), row["id"],
                        ),
                    )

    def request_cancel(self, task_id: str) -> dict:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None:
                raise ValueError("Unknown task")
            if task["deleted_at"] is not None:
                raise ValueError("Task has been deleted")
            if task["devin_task_id"] and task["status"] in (
                "prepared", "completed", "failed"
            ):
                conn.execute(
                    "UPDATE coder_queue SET devin_cancel_requested = 1, "
                    "cancel_error = '', updated_at = ? WHERE id = ?",
                    (time.time(), task_id),
                )
                updated = self._get(conn, task_id)
                assert updated is not None
                return updated
            if task["status"] == "queued":
                status = "cancelled"
            elif task["status"] == "running":
                status = "cancel_requested"
            elif task["status"] in ("cancel_requested", "cancelled"):
                return task
            else:
                raise ValueError(f"Cannot cancel a task in state {task['status']}")
            conn.execute(
                "UPDATE coder_queue SET status = ?, updated_at = ? WHERE id = ?",
                (status, time.time(), task_id),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def request_delete(self, task_id: str) -> dict:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None:
                raise ValueError("Unknown task")
            if task["deleted_at"] is not None:
                return task
            now = time.time()
            if task["status"] == "interrupted":
                raise ValueError("Cannot delete a task with an uncertain worker state")
            if task["status"] in ("running", "cancel_requested"):
                conn.execute(
                    "UPDATE coder_queue SET status = 'cancel_requested', "
                    "delete_requested = 1, updated_at = ? WHERE id = ?",
                    (now, task_id),
                )
            elif task["devin_task_id"] and task["status"] != "cancelled":
                conn.execute(
                    "UPDATE coder_queue SET devin_cancel_requested = 1, "
                    "delete_requested = 1, cancel_error = '', updated_at = ? "
                    "WHERE id = ?",
                    (now, task_id),
                )
            else:
                status = "cancelled" if task["status"] == "queued" else task["status"]
                conn.execute(
                    "UPDATE coder_queue SET status = ?, delete_requested = 1, "
                    "deleted_at = ?, updated_at = ? WHERE id = ?",
                    (status, now, now, task_id),
                )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def interrupt(self, task_id: str, claim_token: str, reason: str) -> dict:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or not claim_token or task["claim_token"] != claim_token:
                raise ValueError("Unknown task or invalid claim token")
            if task["status"] not in ("running", "cancel_requested"):
                raise ValueError(f"Cannot interrupt a task in state {task['status']}")
            conn.execute(
                "UPDATE coder_queue SET status = 'interrupted', result = ?, "
                "updated_at = ? WHERE id = ?",
                (reason[:2000], time.time(), task_id),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def link_devin(self, task_id: str, claim_token: str, devin_task_id: str) -> None:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if (
                task is None
                or not claim_token
                or task["claim_token"] != claim_token
                or task["status"] not in ("running", "cancel_requested", "interrupted")
            ):
                raise ValueError("Cannot link Devin to this Coder claim")
            if task["devin_task_id"] and task["devin_task_id"] != devin_task_id:
                raise ValueError("Multiple Devin tasks were prepared for one request")
            duplicate = conn.execute(
                "SELECT id FROM coder_queue WHERE devin_task_id = ? AND id != ?",
                (devin_task_id, task_id),
            ).fetchone()
            if duplicate:
                raise ValueError("Devin task belongs to another Coder request")
            conn.execute(
                "UPDATE coder_queue SET devin_task_id = ?, updated_at = ? WHERE id = ?",
                (devin_task_id, time.time(), task_id),
            )

    def finish(
        self,
        task_id: str,
        claim_token: str,
        status: str,
        *,
        result: str = "",
        devin_task_id: str | None = None,
    ) -> dict:
        if status not in _FINISHED:
            raise ValueError(f"Invalid final status: {status}")
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or task["claim_token"] != claim_token or not claim_token:
                raise ValueError("Unknown task or invalid claim token")
            if task["status"] not in ("running", "cancel_requested"):
                raise ValueError(f"Cannot finish a task in state {task['status']}")
            if status == "cancelled" and task["status"] != "cancel_requested":
                raise ValueError("Cancellation was not requested")
            if task["devin_task_id"]:
                if devin_task_id and devin_task_id != task["devin_task_id"]:
                    raise ValueError("Prepared Devin task does not match the claim")
                devin_task_id = task["devin_task_id"]
                if status == "completed":
                    status = "prepared"
            auto_pending = bool(
                status == "prepared" and devin_task_id and task["auto_launch_devin"]
            )
            conn.execute(
                "UPDATE coder_queue SET status = ?, claim_token = NULL, "
                "owner_pid = CASE WHEN ? THEN owner_pid ELSE NULL END, "
                "owner_start = CASE WHEN ? THEN owner_start ELSE NULL END, "
                "auto_launch_devin = CASE WHEN ? THEN auto_launch_devin ELSE 0 END, "
                "result = ?, devin_task_id = ?, updated_at = ?, "
                "devin_cancel_requested = CASE WHEN "
                "(delete_requested = 1 OR status = 'cancel_requested') "
                "AND ? IS NOT NULL THEN 1 ELSE devin_cancel_requested END, "
                "deleted_at = CASE WHEN delete_requested = 1 AND ? IS NULL "
                "THEN ? ELSE deleted_at END WHERE id = ?",
                (
                    status, auto_pending, auto_pending, auto_pending, result[:2000],
                    devin_task_id, time.time(),
                    devin_task_id, devin_task_id, time.time(), task_id,
                ),
            )
            conn.execute(
                "UPDATE managed_agents SET status = 'idle', current_activity = '', "
                "updated_at = ? WHERE id = ? AND status = 'running'",
                (time.time(), task["agent_id"]),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated
    def begin_devin_launch(
        self, devin_task_id: str, *, approved_coder_task_id: str | None = None
    ) -> str | None:
        owner_pid = os.getpid()
        owner_start = _process_start(owner_pid)
        if owner_start is None:
            raise RuntimeError("Cannot verify the Devin launch owner")
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM coder_queue WHERE devin_task_id = ?",
                (devin_task_id,),
            ).fetchall()
            if not row:
                if approved_coder_task_id is not None:
                    raise ValueError("The approved Devin task is not linked")
                if conn.execute(
                    "SELECT 1 FROM coder_queue WHERE status IN "
                    "('running', 'cancel_requested', 'interrupted') LIMIT 1"
                ).fetchone():
                    raise ValueError("Coder preparation is still in progress")
                return None
            if len(row) != 1:
                raise ValueError("Devin task belongs to multiple Coder tasks")
            task = dict(row[0])
            if approved_coder_task_id is not None and (
                task["id"] != approved_coder_task_id or not task["auto_launch_devin"]
            ):
                raise ValueError("The Devin launch was not approved for this task")
            if (
                task["status"] != "prepared"
                or task["deleted_at"] is not None
                or task["delete_requested"]
                or task["devin_cancel_requested"]
                or task["devin_launching"]
                or task["devin_launch_uncertain"]
            ):
                raise ValueError("The linked Coder task cannot launch Devin")
            conn.execute(
                "UPDATE coder_queue SET devin_launching = 1, auto_launch_devin = 0, "
                "devin_launch_uncertain = 0, devin_launch_owner_pid = ?, "
                "devin_launch_owner_start = ?, owner_pid = NULL, owner_start = NULL, "
                "updated_at = ? "
                "WHERE id = ?",
                (owner_pid, owner_start, time.time(), task["id"]),
            )
            return task["id"]

    def end_devin_launch(
        self, task_id: str, *, error: str = "", clear_uncertain: bool = False
    ) -> dict:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or not task["devin_launching"]:
                raise ValueError("No Devin launch is in progress")
            conn.execute(
                "UPDATE coder_queue SET devin_launching = 0, "
                "devin_launch_uncertain = CASE WHEN ? THEN 0 "
                "ELSE devin_launch_uncertain END, devin_launch_owner_pid = NULL, "
                "devin_launch_owner_start = NULL, "
                "status = CASE WHEN ? != '' AND status = 'prepared' "
                "AND devin_cancel_requested = 0 THEN 'failed' ELSE status END, "
                "result = CASE WHEN ? != '' THEN ? ELSE result END, updated_at = ? "
                "WHERE id = ?",
                (clear_uncertain, error, error, error[:2000], time.time(), task_id),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def fail_unstarted_auto_launch(self, task_id: str, message: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE coder_queue SET status = 'failed', auto_launch_devin = 0, "
                "owner_pid = NULL, owner_start = NULL, result = ?, updated_at = ? "
                "WHERE id = ? AND status = 'prepared' "
                "AND auto_launch_devin = 1 AND devin_launching = 0 "
                "AND devin_cancel_requested = 0 AND delete_requested = 0",
                (message[:2000], time.time(), task_id),
            )

    def mark_auto_launch_uncertain(self, task_id: str, message: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE coder_queue SET devin_launch_uncertain = 1, "
                "auto_launch_devin = 0, result = ?, updated_at = ? "
                "WHERE id = ? AND status = 'prepared' AND deleted_at IS NULL",
                (message[:2000], time.time(), task_id),
            )

    def mark_devin_launch_uncertain(self, task_id: str) -> dict:
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or not task["devin_launching"]:
                raise ValueError("No Devin launch is in progress")
            conn.execute(
                "UPDATE coder_queue SET devin_launch_uncertain = 1, updated_at = ? "
                "WHERE id = ?",
                (time.time(), task_id),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def resolve_uncertain(self, task_id: str, expected_updated_at: float) -> dict:
        """Record a user-verified stop without claiming the work succeeded."""
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or task["deleted_at"] is not None:
                raise ValueError("Unknown task")
            if task["updated_at"] != expected_updated_at:
                raise ValueError("Task changed during verification; retry")
            if task["status"] != "interrupted" and not task["devin_launch_uncertain"]:
                raise ValueError("Task is not in a recoverable uncertain state")
            if task["devin_launching"] and not task["devin_launch_uncertain"]:
                raise ValueError("The Devin launch is still in progress")
            if task["status"] == "interrupted":
                pid, started = task["owner_pid"], task["owner_start"]
                if not pid or not started:
                    raise ValueError("Cannot verify the Coder worker identity")
                if _process_start(pid) == started:
                    raise ValueError("The Coder worker process is still alive")
            now = time.time()
            result = (
                f"{task['result']}\nStopped after manual verification; "
                "the execution outcome remains unknown."
            ).strip()
            conn.execute(
                "UPDATE coder_queue SET status = 'failed', claim_token = NULL, "
                "owner_pid = NULL, owner_start = NULL, result = ?, "
                "devin_launching = 0, devin_launch_uncertain = 0, "
                "devin_launch_owner_pid = NULL, devin_launch_owner_start = NULL, "
                "devin_cancel_requested = 0, cancel_error = '', updated_at = ?, "
                "deleted_at = CASE WHEN delete_requested = 1 THEN ? "
                "ELSE deleted_at END WHERE id = ?",
                (result[:2000], now, now, task_id),
            )
            conn.execute(
                "UPDATE managed_agents SET status = 'idle', current_activity = '', "
                "updated_at = ? WHERE id = ? AND status = 'running'",
                (now, task["agent_id"]),
            )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated

    def note_devin_cancel_error(self, task_id: str, message: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "UPDATE coder_queue SET cancel_error = ?, updated_at = ? "
                "WHERE id = ? AND devin_cancel_requested = 1",
                (message[:2000], time.time(), task_id),
            )

    def settle_devin_cancel(
        self, task_id: str, *, status: str = "cancelled", error: str = ""
    ) -> dict:
        if status not in ("cancelled", "completed", "failed"):
            raise ValueError("Invalid Devin cancellation outcome")
        with self._transaction() as conn:
            task = self._get(conn, task_id)
            if task is None or not task["devin_cancel_requested"]:
                raise ValueError("No Devin cancellation is pending")
            if task["devin_launching"]:
                raise ValueError("The Devin launch has not been resolved")
            now = time.time()
            if error:
                conn.execute(
                    "UPDATE coder_queue SET cancel_error = ?, updated_at = ? "
                    "WHERE id = ?",
                    (error[:2000], now, task_id),
                )
            else:
                conn.execute(
                    "UPDATE coder_queue SET status = ?, devin_cancel_requested = 0, "
                    "auto_launch_devin = 0, owner_pid = NULL, owner_start = NULL, "
                    "cancel_error = '', updated_at = ?, deleted_at = "
                    "CASE WHEN delete_requested = 1 THEN ? ELSE deleted_at END "
                    "WHERE id = ?",
                    (status, now, now, task_id),
                )
            updated = self._get(conn, task_id)
            assert updated is not None
            return updated
