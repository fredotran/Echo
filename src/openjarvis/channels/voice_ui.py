"""Loopback-only status endpoint for the standalone voice channel."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ORIGINS = {
    "tauri://localhost",
    "http://tauri.localhost",
    "http://localhost:5173",
    "https://localhost:5173",
    "http://localhost:5174",
    "https://localhost:5174",
}
_WRITE_ORIGINS = {"tauri://localhost", "http://tauri.localhost"}
_TASK_ID = re.compile(r"^[0-9a-f]{32}$")


class VoiceStatusServer:
    def __init__(self, channel: Any, port: int, state_file: Path | None = None):
        self.channel = channel
        self.port = port
        self.state_file = state_file or Path.home() / ".openjarvis" / "hydro-ui.json"
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.token_file: Path | None = None
        self._token = secrets.token_urlsafe(32)

    def start(self) -> bool:
        channel = self.channel
        token = self._token
        routes = {
            "/voice/state": lambda: channel.ui_snapshot(),
            "/voice/debug": lambda: channel.debug_snapshot(),
            "/voice/tasks": lambda: channel.tasks_snapshot(),
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                snapshot = routes.get(self.path)
                if snapshot is None:
                    self._respond(404, {"error": "not found"})
                    return
                self._respond(200, snapshot())

            def do_OPTIONS(self) -> None:
                if self.path not in routes and self.path != "/voice/coder-tasks":
                    self._respond(404, {"error": "not found"})
                    return
                self._respond(204, None)

            def do_POST(self) -> None:
                if self.path not in ("/voice/coder-tasks", "/voice/exit"):
                    self._respond(404, {"error": "not found"})
                    return
                origin = self.headers.get("Origin", "")
                authorization = self.headers.get("Authorization", "")
                if origin not in _WRITE_ORIGINS or not secrets.compare_digest(
                    authorization.encode(), f"Bearer {token}".encode()
                ):
                    self._respond(403, {"error": "forbidden"})
                    return
                if self.path == "/voice/exit":
                    try:
                        channel.request_exit()
                    except Exception:
                        logger.exception("Could not request voice exit")
                        self._respond(500, {"error": "Could not request exit"})
                        return
                    self._respond(200, {"exiting": True})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 4096:
                        raise ValueError("Invalid request length")
                    payload = json.loads(self.rfile.read(length))
                    if not isinstance(payload, dict):
                        raise ValueError("Invalid request")
                    task_id = payload.get("task_id")
                    action = payload.get("action")
                    if (
                        not isinstance(task_id, str)
                        or not _TASK_ID.fullmatch(task_id)
                        or action not in ("cancel", "delete", "resolve")
                    ):
                        raise ValueError("Invalid task action")
                    result = channel.coder_task_action(task_id, action)
                except (ValueError, json.JSONDecodeError) as exc:
                    self._respond(400, {"error": str(exc)})
                    return
                except Exception:
                    logger.exception("Could not manage Coder task")
                    self._respond(500, {"error": "Could not manage Coder task"})
                    return
                self._respond(200, result)

            def _respond(self, status: int, body: dict | None) -> None:
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                self.send_header("Cache-Control", "no-store")
                origin = self.headers.get("Origin")
                if origin in _ORIGINS:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                    methods = (
                        "POST, OPTIONS"
                        if self.path == "/voice/coder-tasks"
                        else "GET, OPTIONS"
                    )
                    self.send_header("Access-Control-Allow-Methods", methods)
                    if self.path == "/voice/coder-tasks":
                        self.send_header(
                            "Access-Control-Allow-Headers",
                            "Authorization, Content-Type",
                        )
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("Voice status: " + format, *args)

        if not 1 <= self.port <= 65535:
            logger.warning("Invalid voice UI port: %s", self.port)
            return False
        for port in range(self.port, min(self.port + 10, 65535) + 1):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
                break
            except OSError as exc:
                logger.debug("Voice UI port %s unavailable: %s", port, exc)
        if self.server is None:
            logger.warning("No voice UI port available starting at %s", self.port)
            return False
        self.port = self.server.server_address[1]
        self.token_file = self.state_file.with_name(f"hydro-ui-token-{self.port}")
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            token_fd = os.open(self.token_file, flags, 0o600)
            with os.fdopen(token_fd, "w") as file:
                os.fchmod(file.fileno(), 0o600)
                file.write(self._token)
            payload = json.dumps({
                "pid": os.getpid(), "port": self.port, "started_at": time.time()
            })
            fd = os.open(self.state_file, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w") as file:
                file.write(payload)
        except OSError:
            logger.exception("Could not write voice UI discovery file")
            self.server.server_close()
            self.server = None
            self._remove_token()
            return False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return True

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            if self.thread is not None:
                self.thread.join()
            self.server = None
        try:
            if json.loads(self.state_file.read_text()).get("pid") == os.getpid():
                self.state_file.unlink()
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logger.warning("Could not remove voice UI discovery file", exc_info=True)
        self._remove_token()

    def _remove_token(self) -> None:
        try:
            if self.token_file and self.token_file.read_text() == self._token:
                self.token_file.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove voice UI token file", exc_info=True)
