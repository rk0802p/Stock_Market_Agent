"""Unit tests for stock_agent.agent with a scripted fake LLM."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import requests

from stock_agent.agent import (
    LLMProviderError,
    LLMResponse,
    OpenAICompatibleLLM,
    StockAgent,
    StockToolbox,
    ToolCall,
    get_configured_llm,
)
from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.processing import load_stock_data


class ScriptedFakeLLM:
    """Fake LLM that replays a scripted sequence of LLMResponse objects."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def test_agent_executes_scripted_tool_calls() -> None:
    """Agent runs get_snapshot, compare, screen, and get_indicators then returns final answer."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    fake_hist = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(60)],
            "High": [101.0 + i for i in range(60)],
            "Low": [99.0 + i for i in range(60)],
            "Close": [100.5 + i for i in range(60)],
            "Volume": [1_000_000] * 60,
        },
        index=dates,
    )
    toolbox = StockToolbox(df, history_fetcher=lambda _sym: fake_hist)

    fake_llm = ScriptedFakeLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="1", name="get_snapshot", arguments={"symbol": "RELIANCE"}),
                    ToolCall(id="2", name="get_indicators", arguments={"symbol": "RELIANCE"}),
                ],
            ),
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="3",
                        name="compare",
                        arguments={"symbol_a": "RELIANCE", "symbol_b": "TCS"},
                    ),
                    ToolCall(
                        id="4",
                        name="screen",
                        arguments={"filters": {"min_pChange": -100, "limit": 3}},
                    ),
                ],
            ),
            LLMResponse(content="RELIANCE and TCS snapshots and indicators retrieved."),
        ]
    )

    agent = StockAgent(fake_llm, toolbox)
    result = agent.ask("Compare RELIANCE and TCS")

    assert result.answer == "RELIANCE and TCS snapshots and indicators retrieved."
    assert result.tool_calls_used == 4
    assert [step.name for step in result.tool_trace] == [
        "get_snapshot",
        "get_indicators",
        "compare",
        "screen",
    ]
    assert result.tool_trace[0].result["symbol"] == "RELIANCE"
    assert result.tool_trace[1].result["sma50"] is not None
    assert len(result.tool_trace[3].result) <= 3


def test_agent_enforces_max_tool_calls_bound() -> None:
    """Agent stops cleanly when an LLM keeps requesting tools past max_tool_calls=5."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    toolbox = StockToolbox(df, history_fetcher=lambda _sym: None)

    infinite_tool_llm = ScriptedFakeLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall(id="x", name="get_snapshot", arguments={"symbol": "TCS"})],
            )
        ]
    )

    agent = StockAgent(infinite_tool_llm, toolbox, max_tool_calls=5)
    result = agent.ask("Loop forever")

    assert result.tool_calls_used == 5
    assert len(result.tool_trace) == 5
    assert "maximum tool call limit" in result.answer.lower()


def test_get_configured_llm_env_detection(monkeypatch) -> None:
    """get_configured_llm returns None when unset and detects OpenAI/Gemini/Ollama."""
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(var, raising=False)
    assert get_configured_llm() is None

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    llm = get_configured_llm()
    assert isinstance(llm, OpenAICompatibleLLM)
    assert "generativelanguage.googleapis.com" in llm.base_url


def test_openai_compatible_llm_complete_parses_tool_calls(monkeypatch) -> None:
    """OpenAICompatibleLLM.complete sends payload and parses tool_calls + content."""
    captured: dict[str, object] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "get_snapshot",
                                        "arguments": '{"symbol": "TCS"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

    def _fake_post(url: str, *, headers: dict, json: dict, timeout: int):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr("stock_agent.agent.requests.post", _fake_post)

    client = OpenAICompatibleLLM(api_key="sk-test", base_url="https://api.example.com/v1/", model="m1")
    resp = client.complete(messages=[{"role": "user", "content": "hi"}], tools=[])

    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert resp.content is None
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_snapshot"
    assert resp.tool_calls[0].arguments == {"symbol": "TCS"}


def test_openai_compatible_llm_handles_malformed_tool_args_and_http_error(monkeypatch) -> None:
    """Malformed tool arguments fall back to {}; RequestException raises LLMProviderError."""

    class _BadArgsResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {"name": "get_snapshot", "arguments": "{not-json"},
                                }
                            ],
                        }
                    }
                ]
            }

    monkeypatch.setattr("stock_agent.agent.requests.post", lambda *_a, **_kw: _BadArgsResp())
    client = OpenAICompatibleLLM(api_key="sk-test", base_url="https://api.example.com/v1", model="m1")
    resp = client.complete(messages=[{"role": "user", "content": "hi"}], tools=[])
    assert resp.tool_calls[0].arguments == {}

    def _raise_timeout(*_a, **_kw):
        raise requests.Timeout("timed out")

    monkeypatch.setattr("stock_agent.agent.requests.post", _raise_timeout)
    with pytest.raises(LLMProviderError):
        client.complete(messages=[{"role": "user", "content": "hi"}], tools=[])

    df = load_stock_data(SAMPLE_DATA_PATH)
    agent = StockAgent(client, StockToolbox(df, history_fetcher=lambda _s: None))
    result = agent.ask("What about TCS?")
    assert "unable to reach" in result.answer.lower()
    assert result.tool_calls_used == 0


def test_get_configured_llm_openai_and_ollama(monkeypatch) -> None:
    """get_configured_llm supports OpenAI and Ollama env vars."""
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")
    ollama_llm = get_configured_llm()
    assert isinstance(ollama_llm, OpenAICompatibleLLM)
    assert ollama_llm.model == "llama3.1"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    openai_llm = get_configured_llm()
    assert isinstance(openai_llm, OpenAICompatibleLLM)
    assert openai_llm.api_key == "sk-openai"


def test_toolbox_screen_filters_and_unknown_tool() -> None:
    """StockToolbox.screen filters by industry/RSI and dispatch handles unknown tools."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    hist = pd.DataFrame(
        {
            "Open": [100.0] * 20,
            "High": [105.0] * 20,
            "Low": [95.0] * 20,
            "Close": [100.0 + i for i in range(20)],
            "SMA50": [105.0] * 20,
            "SMA200": [100.0] * 20,
            "RSI14": [55.0] * 20,
            "MACD": [1.0] * 20,
            "MACD_SIGNAL": [0.5] * 20,
        }
    )
    toolbox = StockToolbox(df, history_fetcher=lambda _sym: hist)

    screened = toolbox.screen({"industry": "IT Services & Consulting", "min_pChange": -5.0, "max_pChange": 10.0, "limit": 5})
    assert isinstance(screened, list)

    unknown = toolbox.dispatch("nonexistent_tool", {})
    assert "error" in unknown
