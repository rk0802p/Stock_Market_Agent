"""Scraper module for fetching NIFTY 50 snapshot data from NSE India."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import requests

from stock_agent.config import (
    DEFAULT_HEADERS,
    NSE_BASE_URL,
    NSE_NIFTY50_URL,
    RAW_DATA_PATH,
    REQUEST_TIMEOUT,
)

logger = logging.getLogger(__name__)


def fetch_nifty50(session: requests.Session | None = None) -> dict[str, Any]:
    """Fetch the latest NIFTY 50 index and constituent data from NSE India.

    Args:
        session: Optional pre-configured ``requests.Session`` to reuse.

    Returns:
        Parsed JSON payload returned by the NSE API.

    Raises:
        requests.RequestException: If the HTTP request fails.
        ValueError: If the response body is not valid JSON.
    """
    owns_session = session is None
    client = session or requests.Session()
    try:
        logger.info("Warming up NSE session cookies")
        warmup = client.get(NSE_BASE_URL, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT)
        warmup.raise_for_status()

        logger.info("Fetching NIFTY 50 data from %s", NSE_NIFTY50_URL)
        response = client.get(NSE_NIFTY50_URL, headers=DEFAULT_HEADERS, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        return payload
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
