"""Scraper module for fetching NIFTY 50 snapshot data from NSE India."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from stock_agent.config import (
    DEFAULT_HEADERS,
    MAX_RETRIES,
    NSE_BASE_URL,
    NSE_NIFTY50_URL,
    RAW_DATA_PATH,
    REQUEST_TIMEOUT,
    RETRY_BACKOFF_SECONDS,
)

logger = logging.getLogger(__name__)


class NSEFetchError(Exception):
    """Base exception raised when fetching data from NSE fails."""


class NSEAuthError(NSEFetchError):
    """Raised when NSE rejects the request with HTTP 401 or 403."""


class NSETimeoutError(NSEFetchError):
    """Raised when an NSE request times out."""


class NSEInvalidResponseError(NSEFetchError):
    """Raised when NSE returns malformed JSON or an unexpected payload type."""


def fetch_nifty50(
    session: requests.Session | None = None,
    *,
    max_retries: int = MAX_RETRIES,
    backoff_seconds: float = RETRY_BACKOFF_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch the latest NIFTY 50 index and constituent data from NSE India.

    Performs a cookie warm-up request to the NSE homepage before querying the
    equity-stockIndices endpoint, using browser-like headers and exponential
    backoff retries.

    Args:
        session: Optional pre-configured ``requests.Session`` to reuse.
        max_retries: Maximum number of attempts before failing.
        backoff_seconds: Initial backoff delay in seconds (doubled each retry).
        sleep_fn: Sleep callable used between retries (injectable for testing).

    Returns:
        Parsed JSON payload returned by the NSE API.

    Raises:
        NSEAuthError: On HTTP 401/403 responses.
        NSETimeoutError: On request timeouts.
        NSEInvalidResponseError: On malformed JSON or non-dict payloads.
        NSEFetchError: On other HTTP or transport failures after retries.
    """
    owns_session = session is None
    client = session or requests.Session()
    last_error: NSEFetchError | None = None

    try:
        for attempt in range(1, max(1, max_retries) + 1):
            try:
                logger.info("NSE fetch attempt %d/%d: warming up cookies", attempt, max_retries)
                warmup = client.get(
                    NSE_BASE_URL, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT
                )
                warmup.raise_for_status()

                logger.info("Fetching NIFTY 50 data from %s", NSE_NIFTY50_URL)
                response = client.get(
                    NSE_NIFTY50_URL, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT
                )
                response.raise_for_status()

                try:
                    payload = response.json()
                except (ValueError, json.JSONDecodeError) as exc:
                    raise NSEInvalidResponseError(
                        f"Malformed JSON from NSE API: {exc}"
                    ) from exc

                if not isinstance(payload, dict):
                    raise NSEInvalidResponseError(
                        f"Expected JSON object from NSE API, got {type(payload).__name__}"
                    )

                return payload

            except requests.Timeout as exc:
                last_error = NSETimeoutError(f"NSE request timed out: {exc}")
                logger.warning("Attempt %d/%d timed out: %s", attempt, max_retries, exc)
            except requests.HTTPError as exc:
                status_code = exc.response.status_code if exc.response is not None else None
                if status_code in (401, 403):
                    last_error = NSEAuthError(
                        f"NSE rejected request with HTTP {status_code}: {exc}"
                    )
                else:
                    last_error = NSEFetchError(
                        f"NSE HTTP error ({status_code}): {exc}"
                    )
                logger.warning("Attempt %d/%d failed with HTTP error: %s", attempt, max_retries, exc)
            except NSEInvalidResponseError as exc:
                last_error = exc
                logger.warning("Attempt %d/%d returned invalid JSON: %s", attempt, max_retries, exc)
            except requests.RequestException as exc:
                last_error = NSEFetchError(f"NSE request failed: {exc}")
                logger.warning("Attempt %d/%d failed: %s", attempt, max_retries, exc)

            if attempt < max_retries:
                delay = backoff_seconds * (2 ** (attempt - 1))
                logger.info("Retrying in %.1f seconds...", delay)
                sleep_fn(delay)

        assert last_error is not None
        raise last_error
    finally:
        if owns_session:
            client.close()


def save_raw_data(payload: dict[str, Any], output_path: Path = RAW_DATA_PATH) -> Path:
    """Persist raw JSON payload to disk, creating parent directories if needed.

    Args:
        payload: Raw NIFTY 50 JSON dictionary.
        output_path: Destination file path.

    Returns:
        The path where the JSON file was written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)
    logger.info("Saved raw NIFTY 50 payload to %s", output_path)
    return output_path


def main() -> None:
    """CLI entry point to fetch and save NIFTY 50 snapshot data."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    payload = fetch_nifty50()
    save_raw_data(payload)


if __name__ == "__main__":
    main()
