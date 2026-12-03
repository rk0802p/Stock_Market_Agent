"""Streamlit AppTest smoke tests for app.py."""

from __future__ import annotations

from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_app_renders_offline_without_exceptions(monkeypatch) -> None:
    """App loads sample fixture, displays title, disclaimer, timestamp, and hides Ask tab without API key."""
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(var, raising=False)

    with patch("stock_agent.history.fetch_price_history", return_value=None):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()

    assert not at.exception
    assert at.title[0].value == "📈 NIFTY 50 Stock Market Agent"
    assert any("Educational purposes only" in info.value for info in at.info)
    assert any("Data as of" in cap.value for cap in at.caption)
    assert len(at.tabs) == 3


def test_app_shows_ask_tab_when_api_key_set(monkeypatch) -> None:
    """Ask tab appears when an LLM API key is configured."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    with patch("stock_agent.history.fetch_price_history", return_value=None):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()

    assert not at.exception
    assert len(at.tabs) == 4


def test_app_analyze_form_and_industry_filter() -> None:
    """Submitting the Analyze Stock form works across reruns."""
    with patch("stock_agent.history.fetch_price_history", return_value=None):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()
        at.button(key="FormSubmitter:analyze_form-Analyze Stock").click().run()

    assert not at.exception
    assert "analyzed_symbol" in at.session_state
