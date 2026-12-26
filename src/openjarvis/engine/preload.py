"""Best-effort LLM preload for latency-sensitive always-on use.

Ollama unloads models from memory after 5 idle minutes by default, so the
first voice turn after a quiet evening pays the full weight-loading cost
(several seconds). An empty ``/api/generate`` request is Ollama's documented
preload hook: it loads the weights without generating anything, and the
``keep_alive`` parameter controls how long the model stays resident.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DURATION_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(s|m|h)?\s*$")
_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, None: 1.0}


def parse_keep_alive_seconds(value: str) -> Optional[float]:
    """Parse an Ollama duration (``"30m"``, ``"2h"``, ``"90s"``) into seconds.

    Returns ``None`` for a negative value — Ollama reads that as "never
    unload", so there is nothing to refresh. Invalid input falls back to the
    default 30 minutes rather than disabling the warmer silently.
    """
    match = _DURATION_RE.match(str(value))
    if not match:
        logger.warning("Unparseable llm_keep_alive %r — assuming 30m", value)
        return 1800.0
    seconds = float(match.group(1)) * _UNIT_SECONDS[match.group(2)]
    if seconds < 0:
        return None
    return max(seconds, 1.0)


def warm_ollama_model(
    host: str,
    model: str,
    keep_alive: str,
    *,
    timeout: float = 120.0,
) -> bool:
    """Ask Ollama to load ``model`` into memory. Returns True on success.

    An empty prompt means no tokens are generated — the request only pays
    the weight loading once, in the background, instead of in the middle of
    the user's first turn.
    """
    import httpx

    try:
        resp = httpx.post(
            f"{host.rstrip('/')}/api/generate",
            json={"model": model, "keep_alive": keep_alive},
            timeout=timeout,
        )
    except Exception as exc:
        logger.debug("LLM warmup request failed (%s): %s", host, exc)
        return False
    if resp.status_code != 200:
        logger.debug(
            "LLM warmup rejected for %s: HTTP %s — is the model pulled?",
            model,
            resp.status_code,
        )
        return False
    return True


def warm_configured_llm(config: Any, keep_alive: str) -> Optional[str]:
    """Preload the chat model read from ``config``. Returns the model name.

    Only Ollama needs this: server engines like vLLM keep their weights
    resident by design, and cloud providers have nothing to load locally.
    Any failure is logged at debug level and returns ``None`` — warming is
    an optimization, never a reason to break the voice channel.
    """
    engine = getattr(getattr(config, "engine", None), "default", "") or ""
    if engine != "ollama":
        return None
    intelligence = getattr(config, "intelligence", None)
    candidates = [
        (getattr(intelligence, "model_chat", "") or "").strip(),
        (getattr(intelligence, "default_model", "") or "").strip(),
        *getattr(intelligence, "fallback_chain", []),
    ]
    host = getattr(config.engine.ollama, "host", "") or "http://localhost:11434"
    for model in dict.fromkeys(c for c in candidates if c):
        if warm_ollama_model(host, model, keep_alive):
            return model
    return None
