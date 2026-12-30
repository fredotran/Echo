"""Request identity propagated to tools executing in worker threads."""

from contextlib import AbstractContextManager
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


@dataclass(frozen=True)
class CoderLaunchApproval:
    coder_task_id: str
    devin_task_id: str
    start_lock: AbstractContextManager | None = None
    stopped: Callable[[], bool] | None = None


voice_turn: ContextVar[VoiceTurn | None] = ContextVar("voice_turn", default=None)
tool_call_id: ContextVar[str] = ContextVar("tool_call_id", default="")
voice_managed_action_confirmed: ContextVar[bool] = ContextVar(
    "voice_managed_action_confirmed", default=False
)
voice_coder_launch_confirmed: ContextVar[bool] = ContextVar(
    "voice_coder_launch_confirmed", default=False
)
coder_execution: ContextVar[CoderExecution | None] = ContextVar(
    "coder_execution", default=None
)
coder_launch_approval: ContextVar[CoderLaunchApproval | None] = ContextVar(
    "coder_launch_approval", default=None
)
