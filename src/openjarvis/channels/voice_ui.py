"""Loopback-only status endpoint for the standalone voice channel."""

from __future__ import annotations

import json
import logging
import os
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


class VoiceStatusServer:
    def __init__(self, channel: Any, port: int, state_file: Path | None = None):
        self.channel = channel
        self.port = port
        self.state_file = state_file or Path.home() / ".openjarvis" / "hydro-ui.json"
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> bool:
        channel = self.channel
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
                if self.path not in routes:
                    self._respond(404, {"error": "not found"})
                    return
                self._respond(204, None)

            def _respond(self, status: int, body: dict | None) -> None:
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                self.send_header("Cache-Control", "no-store")
                origin = self.headers.get("Origin")
                if origin in _ORIGINS:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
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
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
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
