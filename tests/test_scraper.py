"""Offline unit tests for stock_agent.scraper with mocked requests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from stock_agent.config import DEFAULT_HEADERS, NSE_BASE_URL, NSE_NIFTY50_URL, REQUEST_TIMEOUT
from stock_agent.scraper import (
    NSEAuthError,
    NSEFetchError,
    NSEInvalidResponseError,
    NSETimeoutError,
    fetch_nifty50,
)


def _make_response(
    *,
    status_code: int = 200,
    json_data: object = None,
    json_error: Exception | None = None,
) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    if status_code >= 400:
        http_err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = http_err
    else:
        resp.raise_for_status.return_value = None

    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    return resp


def test_fetch_nifty50_success() -> None:
    """Successful fetch performs warm-up, passes browser headers/timeout, returns dict."""
    session = MagicMock(spec=requests.Session)
    warmup_resp = _make_response(status_code=200)
    api_payload = {"timestamp": "21-Mar-2025 16:00:00", "data": [{"symbol": "TCS"}]}
    api_resp = _make_response(status_code=200, json_data=api_payload)
    session.get.side_effect = [warmup_resp, api_resp]

    result = fetch_nifty50(session=session, sleep_fn=lambda _: None)

    assert result == api_payload
    assert session.get.call_count == 2
    first_call, second_call = session.get.call_args_list
    assert first_call.args[0] == NSE_BASE_URL
    assert second_call.args[0] == NSE_NIFTY50_URL
    for call in (first_call, second_call):
        assert call.kwargs["headers"] == DEFAULT_HEADERS
        assert call.kwargs["timeout"] == REQUEST_TIMEOUT
        for key in ("User-Agent", "Accept", "Accept-Language", "Referer"):
            assert key in call.kwargs["headers"]


def test_fetch_nifty50_403_raises_auth_error() -> None:
    """HTTP 403 retries with exponential backoff and raises NSEAuthError."""
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _make_response(status_code=403)
    sleeps: list[float] = []

    with pytest.raises(NSEAuthError):
        fetch_nifty50(session=session, max_retries=3, backoff_seconds=1.0, sleep_fn=sleeps.append)

    assert session.get.call_count == 3
    assert sleeps == [1.0, 2.0]


def test_fetch_nifty50_timeout_raises_timeout_error() -> None:
    """Request timeout retries 3 times and raises NSETimeoutError."""
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.Timeout("Connection timed out")
    sleeps: list[float] = []

    with pytest.raises(NSETimeoutError):
        fetch_nifty50(session=session, max_retries=3, backoff_seconds=0.5, sleep_fn=sleeps.append)

    assert session.get.call_count == 3
    assert sleeps == [0.5, 1.0]


def test_fetch_nifty50_malformed_json_raises_invalid_response() -> None:
    """Malformed JSON response raises NSEInvalidResponseError after retries."""
    session = MagicMock(spec=requests.Session)
    warmup_resp = _make_response(status_code=200)
    bad_json_resp = _make_response(status_code=200, json_error=ValueError("Expecting value"))
    session.get.side_effect = [warmup_resp, bad_json_resp] * 3

    with pytest.raises(NSEInvalidResponseError):
        fetch_nifty50(session=session, max_retries=3, sleep_fn=lambda _: None)


def test_fetch_nifty50_recovers_after_transient_timeout() -> None:
    """A transient timeout on attempt 1 succeeds on attempt 2."""
    session = MagicMock(spec=requests.Session)
    warmup_resp = _make_response(status_code=200)
    api_payload = {"timestamp": "21-Mar-2025 16:00:00", "data": []}
    api_resp = _make_response(status_code=200, json_data=api_payload)
    session.get.side_effect = [requests.Timeout("transient"), warmup_resp, api_resp]
    sleeps: list[float] = []

    result = fetch_nifty50(session=session, max_retries=3, backoff_seconds=1.0, sleep_fn=sleeps.append)

    assert result == api_payload
    assert sleeps == [1.0]


def test_fetch_nifty50_non_dict_json_raises_invalid_response() -> None:
    """Non-object JSON (e.g. list) raises NSEInvalidResponseError."""
    session = MagicMock(spec=requests.Session)
    warmup_resp = _make_response(status_code=200)
    list_resp = _make_response(status_code=200, json_data=[1, 2, 3])
    session.get.side_effect = [warmup_resp, list_resp] * 2

    with pytest.raises(NSEInvalidResponseError):
        fetch_nifty50(session=session, max_retries=2, sleep_fn=lambda _: None)


def test_fetch_nifty50_500_raises_fetch_error() -> None:
    """Non-auth HTTP errors (e.g. 500) raise NSEFetchError."""
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _make_response(status_code=500)

    with pytest.raises(NSEFetchError):
        fetch_nifty50(session=session, max_retries=2, sleep_fn=lambda _: None)


def test_save_raw_data_writes_json(tmp_path) -> None:
    """save_raw_data creates parent dirs and writes valid JSON."""
    from stock_agent.scraper import save_raw_data

    out = tmp_path / "nested" / "raw.json"
    payload = {"timestamp": "21-Mar-2025 16:00:00", "data": []}
    written = save_raw_data(payload, output_path=out)

    assert written == out
    assert out.exists()
    assert '"timestamp"' in out.read_text(encoding="utf-8")


def test_fetch_nifty50_request_exception_and_owned_session_close(monkeypatch) -> None:
    """Generic RequestException raises NSEFetchError and owned session is closed."""
    fake_session = MagicMock(spec=requests.Session)
    fake_session.get.side_effect = requests.ConnectionError("network down")
    monkeypatch.setattr("stock_agent.scraper.requests.Session", lambda: fake_session)

    with pytest.raises(NSEFetchError):
        fetch_nifty50(session=None, max_retries=1, sleep_fn=lambda _: None)

    fake_session.close.assert_called_once()
