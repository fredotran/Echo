"""Read-only status for a voice channel hosted by the server."""

from fastapi import APIRouter, Request

from openjarvis.channels._stubs import ChannelStatus
from openjarvis.server.channel_bridge import ChannelBridge

voice_router = APIRouter(prefix="/v1/voice", tags=["voice"])


@voice_router.get("/state")
def voice_state(request: Request) -> dict:
    channel = getattr(request.app.state, "channel_bridge", None)
    if isinstance(channel, ChannelBridge):
        channel = channel.get_channel("voice")
    if channel is None or not callable(getattr(channel, "ui_snapshot", None)):
        return {"state": "off"}
    if callable(getattr(channel, "status", None)):
        if channel.status() == ChannelStatus.DISCONNECTED:
            return {"state": "off"}
    return channel.ui_snapshot()
