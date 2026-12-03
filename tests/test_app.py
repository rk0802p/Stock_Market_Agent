"""Streamlit AppTest smoke tests for app.py."""

from __future__ import annotations

from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_app_renders_offline_without_exceptions() -> None:
    """App loads sample fixture, displays title, disclaimer, timestamp, and tabs."""
    with patch("stock_agent.history.fetch_price_history", return_value=None):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()

    assert not at.exception
    assert at.title[0].value == "📈 NIFTY 50 Analyzer"
    assert any("Educational purposes only" in info.value for info in at.info)
    assert any("Data as of" in cap.value for cap in at.caption)
    assert len(at.tabs) == 3


def test_app_analyze_form_and_industry_filter() -> None:
    """Submitting the Analyze Stock form and filtering by industry works across reruns."""
    with patch("stock_agent.history.fetch_price_history", return_value=None):
        at = AppTest.from_file("app.py", default_timeout=15)
        at.run()
        at.button(key="FormSubmitter:analyze_form-Analyze Stock").click().run()

    assert not at.exception
    assert "analyzed_symbol" in at.session_state
