from fastapi import FastAPI
from fastapi.testclient import TestClient

from openjarvis.server.auth_middleware import AuthMiddleware
from openjarvis.server.channel_bridge import ChannelBridge
from openjarvis.server.voice_routes import voice_router


def test_voice_route_supports_bridge_and_off_state():
    app = FastAPI()
    app.include_router(voice_router)
    client = TestClient(app)
    assert client.get("/v1/voice/state").json() == {"state": "off"}

    class Voice:
        def ui_snapshot(self):
            return {"state": "listening", "input_level": 0.5}

    bridge = ChannelBridge.__new__(ChannelBridge)
    bridge._channels = {"voice": Voice()}
    app.state.channel_bridge = bridge
    assert client.get("/v1/voice/state").json()["input_level"] == 0.5


def test_voice_route_uses_existing_auth():
    app = FastAPI()
    app.add_middleware(AuthMiddleware, api_key="test-key")
    app.include_router(voice_router)
    client = TestClient(app)
    assert client.get("/v1/voice/state").status_code == 401
    assert client.get(
        "/v1/voice/state", headers={"Authorization": "Bearer test-key"}
    ).json() == {"state": "off"}
