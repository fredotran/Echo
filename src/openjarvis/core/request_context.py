"""Request identity propagated to tools executing in worker threads."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VoiceTurn:
    message_id: str


@dataclass(frozen=True)
class CoderExecution:
    link_devin: Callable[[str], None]
    mark_uncertain: Callable[[str], None]


voice_turn: ContextVar[VoiceTurn | None] = ContextVar("voice_turn", default=None)
tool_call_id: ContextVar[str] = ContextVar("tool_call_id", default="")
voice_managed_action_confirmed: ContextVar[bool] = ContextVar(
    "voice_managed_action_confirmed", default=False
)
coder_execution: ContextVar[CoderExecution | None] = ContextVar(
    "coder_execution", default=None
)
