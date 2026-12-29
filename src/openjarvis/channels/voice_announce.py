"""Localhost announce endpoint for the voice channel.

Runs a small HTTP server inside the ``jarvis hydro`` process so external
programs — task watchers, timers, shell scripts — can make the assistant
speak without any LLM round-trip::

    curl -X POST http://127.0.0.1:8377/announce -d 'Build finished, Sir.'

The posted text is spoken verbatim through TTS. Playback is serialized
with the voice loop by ``VoiceChannel.send`` — announcements never cut a
reply short (but the user can barge in on them like any speech).

The endpoint binds 127.0.0.1 only: it is unreachable from the network.
Any local process can therefore make the assistant speak, which is the
intended trust boundary on a single-user machine — set
``announce_token`` in ``[channel.voice]`` to require a bearer token on
multi-user hosts.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from ._stubs import ChannelStatus

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 16 * 1024
MAX_SPEECH_CHARS = 1000


class _AnnounceHandler(BaseHTTPRequestHandler):
    """Request handler bound to one :class:`VoiceAnnouncer` instance."""

    server_version = "VoiceAnnounce/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        logger.debug("announce endpoint: " + fmt, *args)

    @property
    def _announcer(self) -> "VoiceAnnouncer":
        return self.server.announcer  # type: ignore[attr-defined]

    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            channel = self._announcer.channel
            connected = (
                channel is not None and channel.status() == ChannelStatus.CONNECTED
            )
            self._reply(200, {"status": "ok", "voice_connected": connected})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/announce":
            self._reply(404, {"error": "not found"})
            return
        if not self._announcer.check_token(self.headers.get("Authorization", "")):
            self._reply(401, {"error": "missing or wrong bearer token"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._reply(400, {"error": "empty body"})
            return
        if length > MAX_BODY_BYTES:
            self._reply(400, {"error": f"body over {MAX_BODY_BYTES} bytes"})
            return
        raw = self.rfile.read(length)
        text = self._extract_text(raw)
        if text is None:
            self._reply(400, {"error": 'body must be plain text or JSON {"text": ...}'})
            return
        text = text.strip()
        if not text:
            self._reply(400, {"error": "empty announcement"})
            return
        if len(text) > MAX_SPEECH_CHARS:
            self._reply(400, {"error": f"text over {MAX_SPEECH_CHARS} characters"})
            return
        channel = self._announcer.channel
        if channel is None or channel.status() != ChannelStatus.CONNECTED:
            self._reply(503, {"error": "voice channel not connected", "spoken": False})
            return
        try:
            spoken = bool(channel.send("voice", text))
        except Exception:
            logger.exception("announcement playback failed")
            self._reply(500, {"error": "playback failed", "spoken": False})
            return
        self._reply(200, {"spoken": spoken})

    @staticmethod
    def _extract_text(raw: bytes) -> Optional[str]:
        try:
            body = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        stripped = body.lstrip()
        if stripped.startswith("{"):
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                return None
            text = data.get("text")
            return text if isinstance(text, str) else None
        return body


class VoiceAnnouncer:
    """Tiny localhost HTTP server that speaks POSTed text through a channel.

    Lifecycle mirrors the voice channel: :meth:`start` after
    ``channel.connect()``, :meth:`stop` before ``channel.disconnect()``.
    """

    def __init__(
        self,
        channel: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 8377,
        token: str = "",
    ) -> None:
        self.channel = channel
        self.host = host
        self.port = port
        self.token = token
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def check_token(self, authorization: str) -> bool:
        if not self.token:
            return True
        return authorization == f"Bearer {self.token}"

    def start(self) -> bool:
        """Bind and serve in a daemon thread. Returns False if the port is busy."""
        try:
            server = ThreadingHTTPServer((self.host, self.port), _AnnounceHandler)
        except OSError as exc:
            logger.warning(
                "Announce endpoint cannot bind %s:%d — %s", self.host, self.port, exc
            )
            return False
        server.daemon_threads = True
        server.announcer = self  # type: ignore[attr-defined]
        self._server = server
        self.port = server.server_address[1]
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="voice-announce",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Announce endpoint listening on http://%s:%d/announce", self.host, self.port
        )
        return True

    def stop(self) -> None:
        server = self._server
        if server is not None:
            server.shutdown()
            server.server_close()
            self._server = None
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
        self._thread = None


__all__ = ["VoiceAnnouncer"]
