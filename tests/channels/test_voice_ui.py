import json
import os
import socket
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from openjarvis.channels.voice_ui import VoiceStatusServer


def test_status_endpoint_cors_and_cleanup(tmp_path):
    class Channel:
        def ui_snapshot(self):
            return {"state": "listening", "input_level": 0.5}

        def debug_snapshot(self):
            return {"transcript": [{"text": "bonjour"}]}

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    state_file = tmp_path / "hydro-ui.json"
    server = VoiceStatusServer(Channel(), port, state_file)
    assert server.start()
    try:
        assert json.loads(state_file.read_text())["pid"] == os.getpid()
        url = f"http://127.0.0.1:{server.port}/voice/state"
        request = Request(url, headers={"Origin": "http://tauri.localhost"})
        with urlopen(request, timeout=2) as response:
            assert json.load(response)["input_level"] == 0.5
            assert response.headers["Access-Control-Allow-Origin"] == "http://tauri.localhost"
            assert response.headers["Cache-Control"] == "no-store"
        request = Request(url, headers={"Origin": "https://example.com"})
        with urlopen(request, timeout=2) as response:
            assert response.headers.get("Access-Control-Allow-Origin") is None
        request = Request(
            url, method="OPTIONS", headers={"Origin": "http://localhost:5173"}
        )
        with urlopen(request, timeout=2) as response:
            assert response.status == 204
            assert response.headers["Access-Control-Allow-Methods"] == "GET, OPTIONS"
        debug_url = f"http://127.0.0.1:{server.port}/voice/debug"
        with urlopen(debug_url, timeout=2) as response:
            assert json.load(response)["transcript"] == [{"text": "bonjour"}]
        with pytest.raises(HTTPError) as error:
            urlopen(f"http://127.0.0.1:{server.port}/wrong", timeout=2)
        assert error.value.code == 404
    finally:
        server.stop()
    assert not state_file.exists()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", server.port))


def test_busy_port_uses_and_records_next_available_port(tmp_path):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        server = VoiceStatusServer(None, port, tmp_path / "hydro-ui.json")
        assert server.start()
        try:
            assert server.port > port
            assert json.loads(server.state_file.read_text())["port"] == server.port
        finally:
            server.stop()


def test_discovery_file_owned_by_another_process_is_preserved(tmp_path):
    state_file = tmp_path / "hydro-ui.json"
    state_file.write_text(json.dumps({"pid": os.getpid() + 1}))
    VoiceStatusServer(None, 8010, state_file).stop()
    assert state_file.exists()
