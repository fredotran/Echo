"""Tests for the localhost voice announce endpoint."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from openjarvis.channels._stubs import ChannelStatus
from openjarvis.channels.voice_announce import VoiceAnnouncer


class FakeVoiceChannel:
    """Stand-in for VoiceChannel recording what send() is asked to speak."""

    def __init__(self, connected: bool = True) -> None:
        self.spoken: list[str] = []
        self._status = (
            ChannelStatus.CONNECTED if connected else ChannelStatus.DISCONNECTED
        )

    def status(self) -> ChannelStatus:
        return self._status

    def send(self, channel: str, content: str, **kwargs) -> bool:
        if self._status != ChannelStatus.CONNECTED:
            return False
        self.spoken.append(content)
        return True


def _post(port: int, body, path: str = "/announce", headers: dict | None = None):
    if isinstance(body, str):
        body = body.encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers=headers or {},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _get(port: int, path: str):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return resp.status, json.loads(resp.read())


@pytest.fixture()
def announcer():
    channel = FakeVoiceChannel()
    ann = VoiceAnnouncer(channel, port=0)
    assert ann.start()
    yield channel, ann
    ann.stop()


def test_announce_plain_text_is_spoken(announcer):
    channel, ann = announcer
    status, payload = _post(ann.port, "Task finished, Sir.")
    assert status == 200
    assert payload == {"spoken": True}
    assert channel.spoken == ["Task finished, Sir."]


def test_announce_json_body(announcer):
    channel, ann = announcer
    status, payload = _post(ann.port, json.dumps({"text": "Build done"}))
    assert status == 200
    assert payload["spoken"] is True
    assert channel.spoken == ["Build done"]


def test_announcements_are_serialized_in_order(announcer):
    channel, ann = announcer
    for index in range(3):
        status, _ = _post(ann.port, f"message {index}")
        assert status == 200
    assert channel.spoken == [f"message {index}" for index in range(3)]


def test_empty_body_rejected(announcer):
    _, ann = announcer
    status, payload = _post(ann.port, "")
    assert status == 400
    assert "error" in payload


def test_whitespace_only_rejected(announcer):
    channel, ann = announcer
    status, _ = _post(ann.port, "   \n  ")
    assert status == 400
    assert channel.spoken == []


def test_overlong_text_rejected(announcer):
    channel, ann = announcer
    status, _ = _post(ann.port, "x" * 1001)
    assert status == 400
    assert channel.spoken == []


def test_invalid_json_object_rejected(announcer):
    _, ann = announcer
    status, _ = _post(ann.port, json.dumps({"speech": "wrong key"}))
    assert status == 400


def test_unknown_path_404(announcer):
    _, ann = announcer
    status, _ = _post(ann.port, "hello", path="/speak")
    assert status == 404


def test_disconnected_channel_returns_503():
    channel = FakeVoiceChannel(connected=False)
    ann = VoiceAnnouncer(channel, port=0)
    assert ann.start()
    try:
        status, payload = _post(ann.port, "hello")
        assert status == 503
        assert payload["spoken"] is False
    finally:
        ann.stop()


def test_health_endpoint(announcer):
    _, ann = announcer
    status, payload = _get(ann.port, "/health")
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["voice_connected"] is True


def test_bearer_token_enforced():
    channel = FakeVoiceChannel()
    ann = VoiceAnnouncer(channel, port=0, token="s3cret")
    assert ann.start()
    try:
        status, _ = _post(ann.port, "hello")
        assert status == 401
        status, _ = _post(ann.port, "hello", headers={"Authorization": "Bearer wrong"})
        assert status == 401
        status, _ = _post(ann.port, "hello", headers={"Authorization": "Bearer s3cret"})
        assert status == 200
        assert channel.spoken == ["hello"]
    finally:
        ann.stop()


def test_start_returns_false_when_port_busy(announcer):
    _, first = announcer
    second = VoiceAnnouncer(FakeVoiceChannel(), port=first.port)
    assert not second.start()


def test_stop_shuts_server_down(announcer):
    _, ann = announcer
    port = ann.port
    ann.stop()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/announce", data=b"x", method="POST"
    )
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(req, timeout=2)
