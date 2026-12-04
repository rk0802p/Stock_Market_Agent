"""Provider-agnostic tool-calling stock agent with bounded execution."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import pandas as pd
import requests

from stock_agent.analysis import analyze_stock
from stock_agent.history import fetch_price_history, summarize_indicators

logger = logging.getLogger(__name__)


class LLMProviderError(RuntimeError):
    """Raised when an upstream LLM provider call fails or returns invalid data."""


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Safely parse LLM tool-call arguments into a dictionary."""
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed JSON in tool arguments (%r): %s", raw_args, exc)
        return {}
    return parsed if isinstance(parsed, dict) else {}

MAX_TOOL_CALLS: int = 5


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation returned by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from a tool-calling LLM."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class ToolExecution:
    """Recorded tool call and its JSON-serializable result for UI transparency."""

    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass(frozen=True)
class AgentResult:
    """Final answer and recorded tool trace from ``StockAgent.ask``."""

    answer: str
    tool_trace: list[ToolExecution]
    tool_calls_used: int


class ToolCallingLLM(Protocol):
    """Provider-agnostic interface for chat models supporting tool calls."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Run one chat completion turn given message history and tool schemas."""
        ...


class OpenAICompatibleLLM:
    """Tool-calling client for OpenAI, Gemini OpenAI-compat, and Ollama endpoints."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 30,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send a chat completion request with tool definitions."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": 0.2,
        }
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]["message"]
        except requests.RequestException as exc:
            raise LLMProviderError(f"LLM API request failed: {exc}") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(f"Malformed LLM API response: {exc}") from exc

        parsed_calls: list[ToolCall] = []
        for tc in choice.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = _parse_tool_arguments(fn.get("arguments"))
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id", f"call_{len(parsed_calls)}")),
                    name=str(fn.get("name", "")),
                    arguments=args,
                )
            )
        return LLMResponse(content=choice.get("content"), tool_calls=parsed_calls)


def get_configured_llm() -> ToolCallingLLM | None:
    """Return a configured LLM client from environment variables, or None if unset."""
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return OpenAICompatibleLLM(
            api_key=openai_key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        return OpenAICompatibleLLM(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )

    ollama_url = os.getenv("OLLAMA_BASE_URL")
    ollama_model = os.getenv("OLLAMA_MODEL")
    if ollama_url or ollama_model:
        return OpenAICompatibleLLM(
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            base_url=ollama_url or "http://localhost:11434/v1",
            model=ollama_model or "llama3.1",
        )

    return None


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_snapshot",
            "description": "Get current price, 52W range, returns, and insights for a NIFTY 50 symbol.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_indicators",
            "description": "Get SMA50, SMA200, RSI(14), MACD, and adjusted 1Y return for a symbol.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare",
            "description": "Compare two NIFTY 50 symbols side by side.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol_a": {"type": "string"},
                    "symbol_b": {"type": "string"},
                },
                "required": ["symbol_a", "symbol_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screen",
            "description": "Filter NIFTY 50 stocks by industry or return thresholds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "object",
                        "properties": {
                            "industry": {"type": "string"},
                            "min_pChange": {"type": "number"},
                            "max_pChange": {"type": "number"},
                            "min_perChange30d": {"type": "number"},
                            "min_perChange365d": {"type": "number"},
                            "limit": {"type": "integer"},
                        },
                    }
                },
            },
        },
    },
]


class StockToolbox:
    """Deterministic tool implementations backed by the NIFTY 50 DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        history_fetcher: Callable[[str], pd.DataFrame | None] = fetch_price_history,
    ) -> None:
        self.df = df
        self.history_fetcher = history_fetcher

    def get_snapshot(self, symbol: str) -> dict[str, Any]:
        """Return structured snapshot metrics and insights for ``symbol``."""
        try:
            insights = analyze_stock(self.df, symbol.upper())
            return asdict(insights)
        except ValueError as exc:
            return {"error": str(exc)}

    def get_indicators(self, symbol: str) -> dict[str, Any]:
        """Return technical indicators from 1Y adjusted price history."""
        sym = symbol.upper()
        hist = self.history_fetcher(sym)
        if hist is None or hist.empty:
            return {"symbol": sym, "error": "Historical price data unavailable"}
        summary = summarize_indicators(hist)
        if summary is None:
            return {"symbol": sym, "error": "Insufficient data for indicators"}
        return {"symbol": sym, **asdict(summary)}

    def compare(self, symbol_a: str, symbol_b: str) -> dict[str, Any]:
        """Compare two symbols using their snapshot analyses."""
        return {
            "symbol_a": self.get_snapshot(symbol_a),
            "symbol_b": self.get_snapshot(symbol_b),
        }

    def screen(self, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Filter constituent stocks by industry and numeric return thresholds."""
        if self.df.empty:
            return []
        f = filters or {}
        subset = self.df.copy()

        industry = f.get("industry")
        if industry and "industry" in subset.columns:
            subset = subset[
                subset["industry"].fillna("").str.lower() == str(industry).strip().lower()
            ]

        for filter_key, col, op in (
            ("min_pChange", "pChange", ">="),
            ("max_pChange", "pChange", "<="),
            ("min_perChange30d", "perChange30d", ">="),
            ("min_perChange365d", "perChange365d", ">="),
        ):
            threshold = f.get(filter_key)
            if threshold is not None and col in subset.columns:
                if op == ">=":
                    subset = subset[subset[col] >= float(threshold)]
                else:
                    subset = subset[subset[col] <= float(threshold)]

        limit = int(f.get("limit", 10))
        cols = [
            c
            for c in ("symbol", "companyName", "industry", "lastPrice", "pChange", "perChange30d")
            if c in subset.columns
        ]
        return subset[cols].head(max(1, limit)).to_dict(orient="records")

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a named tool with keyword arguments."""
        if name == "get_snapshot":
            return self.get_snapshot(str(arguments.get("symbol", "")))
        if name == "get_indicators":
            return self.get_indicators(str(arguments.get("symbol", "")))
        if name == "compare":
            return self.compare(
                str(arguments.get("symbol_a", "")),
                str(arguments.get("symbol_b", "")),
            )
        if name == "screen":
            return self.screen(arguments.get("filters"))
        return {"error": f"Unknown tool '{name}'"}


class StockAgent:
    """Bounded tool-calling agent for answering questions about NIFTY 50 stocks."""

    SYSTEM_PROMPT = (
        "You are a factual NIFTY 50 stock data assistant. "
        "Use the provided tools to look up real numbers before answering. "
        "Never give financial advice or buy/sell recommendations."
    )

    def __init__(
        self,
        llm: ToolCallingLLM,
        toolbox: StockToolbox,
        *,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ) -> None:
        self.llm = llm
        self.toolbox = toolbox
        self.max_tool_calls = max_tool_calls

    def ask(self, question: str) -> AgentResult:
        """Answer a user question with at most ``max_tool_calls`` tool executions."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        trace: list[ToolExecution] = []
        calls_used = 0

        for _ in range(self.max_tool_calls + 1):
            try:
                response = self.llm.complete(messages, TOOL_SCHEMAS)
            except LLMProviderError as exc:
                logger.warning("LLM provider error during agent turn: %s", exc)
                return AgentResult(
                    answer=f"Unable to reach the configured LLM provider ({exc}).",
                    tool_trace=trace,
                    tool_calls_used=calls_used,
                )

            if not response.tool_calls:
                return AgentResult(
                    answer=response.content or "No response generated.",
                    tool_trace=trace,
                    tool_calls_used=calls_used,
                )

            assistant_tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in response.tool_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": assistant_tool_calls,
                }
            )

            for tc in response.tool_calls:
                if calls_used >= self.max_tool_calls:
                    return AgentResult(
                        answer=response.content
                        or f"Reached maximum tool call limit ({self.max_tool_calls}).",
                        tool_trace=trace,
                        tool_calls_used=calls_used,
                    )
                result = self.toolbox.dispatch(tc.name, tc.arguments)
                calls_used += 1
                trace.append(ToolExecution(name=tc.name, arguments=tc.arguments, result=result))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result, default=str),
                    }
                )

        return AgentResult(
            answer=f"Reached maximum tool call limit ({self.max_tool_calls}).",
            tool_trace=trace,
            tool_calls_used=calls_used,
        )
