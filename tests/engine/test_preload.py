"""Tests for the LLM preload helper."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from openjarvis.engine.preload import (
    parse_keep_alive_seconds,
    warm_configured_llm,
    warm_ollama_model,
)


def test_parse_keep_alive_units():
    assert parse_keep_alive_seconds("30m") == 1800.0
    assert parse_keep_alive_seconds("90s") == 90.0
    assert parse_keep_alive_seconds("2h") == 7200.0
    assert parse_keep_alive_seconds("45") == 45.0  # bare number = seconds


def test_parse_keep_alive_negative_means_never_unload():
    assert parse_keep_alive_seconds("-1") is None


def test_parse_keep_alive_invalid_falls_back():
    assert parse_keep_alive_seconds("not-a-duration") == 1800.0


def test_warm_ollama_model_posts_empty_generate():
    response = Mock(status_code=200)
    with patch("httpx.post", return_value=response) as post:
        assert warm_ollama_model("http://localhost:11434/", "qwen3.5:9b", "30m")

    args, kwargs = post.call_args
    assert args[0] == "http://localhost:11434/api/generate"
    # No prompt key at all: weights load without generating a single token.
    assert kwargs["json"] == {"model": "qwen3.5:9b", "keep_alive": "30m"}


def test_warm_ollama_model_failures_return_false():
    with patch("httpx.post", side_effect=ConnectionError("down")):
        assert not warm_ollama_model("http://localhost:11434", "m", "30m")
    with patch("httpx.post", return_value=Mock(status_code=404)):
        assert not warm_ollama_model("http://localhost:11434", "m", "30m")


def _config(engine="ollama", model_chat="", default_model="", host="http://h"):
    return SimpleNamespace(
        engine=SimpleNamespace(
            default=engine, ollama=SimpleNamespace(host=host)
        ),
        intelligence=SimpleNamespace(
            model_chat=model_chat, default_model=default_model
        ),
    )


def test_warm_configured_llm_prefers_model_chat():
    with patch(
        "openjarvis.engine.preload.warm_ollama_model", return_value=True
    ) as warm:
        model = warm_configured_llm(
            _config(model_chat="qwen3.5:9b", default_model="other"), "30m"
        )
    assert model == "qwen3.5:9b"
    assert warm.call_args[0][1] == "qwen3.5:9b"


def test_warm_configured_llm_falls_back_to_default_model():
    with patch(
        "openjarvis.engine.preload.warm_ollama_model", return_value=True
    ) as warm:
        model = warm_configured_llm(_config(default_model="qwen3.5:9b"), "30m")
    assert model == "qwen3.5:9b"
    assert warm.call_args[0][0] == "http://h"


def test_warm_configured_llm_skips_non_ollama_engines():
    with patch("openjarvis.engine.preload.warm_ollama_model") as warm:
        result = warm_configured_llm(_config(engine="vllm", model_chat="m"), "30m")
        assert result is None
    warm.assert_not_called()


def test_warm_configured_llm_without_model_is_noop():
    with patch("openjarvis.engine.preload.warm_ollama_model") as warm:
        assert warm_configured_llm(_config(), "30m") is None
    warm.assert_not_called()


def test_warm_configured_llm_propagates_failure_as_none():
    with patch("openjarvis.engine.preload.warm_ollama_model", return_value=False):
        assert warm_configured_llm(_config(model_chat="m"), "30m") is None
