"""Data processing and formatting utilities for NIFTY 50 payloads."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from stock_agent.config import (
    NUMERIC_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SAMPLE_DATA_PATH,
)

logger = logging.getLogger(__name__)


def load_raw_json(path: Path) -> dict[str, Any]:
    """Load a raw NSE JSON payload from disk.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON dictionary.
    """
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def parse_nifty_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert a raw NSE NIFTY 50 payload into a typed pandas DataFrame.

    Args:
        payload: Raw JSON dictionary containing a ``data`` list.

    Returns:
        DataFrame with normalized stock columns and coerced numeric types.
    """
    records = payload.get("data", [])
    formatted_rows: list[dict[str, Any]] = []

    for record in records:
        meta = record.get("meta") or {}
        formatted_rows.append(
            {
                "symbol": record.get("symbol"),
                "companyName": meta.get("companyName"),
                "industry": meta.get("industry"),
                "open": record.get("open"),
                "dayHigh": record.get("dayHigh"),
                "dayLow": record.get("dayLow"),
                "lastPrice": record.get("lastPrice"),
                "previousClose": record.get("previousClose"),
                "change": record.get("change"),
                "pChange": record.get("pChange"),
                "yearHigh": record.get("yearHigh"),
                "yearLow": record.get("yearLow"),
                "totalTradedVolume": record.get("totalTradedVolume"),
                "totalTradedValue": record.get("totalTradedValue"),
                "perChange365d": record.get("perChange365d"),
                "perChange30d": record.get("perChange30d"),
            }
        )

    df = pd.DataFrame(formatted_rows)
    if df.empty:
        return df

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "industry" not in df.columns:
        df["industry"] = "N/A"

    return df


def load_stock_data(json_path: Path | None = None) -> pd.DataFrame:
    """Load NIFTY 50 data from a JSON file, falling back to the bundled sample.

    Args:
        json_path: Optional explicit path to a raw JSON file.

    Returns:
        Parsed DataFrame of NIFTY 50 entries.
    """
    target = json_path if json_path and json_path.exists() else None
    if target is None:
        target = RAW_DATA_PATH if RAW_DATA_PATH.exists() else SAMPLE_DATA_PATH

    logger.info("Loading NIFTY 50 JSON data from %s", target)
    payload = load_raw_json(target)
    df = parse_nifty_payload(payload)
    logger.info("Loaded %d rows from %s", len(df), target)
    return df


def main() -> None:
    """CLI entry point to format raw JSON data and export a CSV."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    df = load_stock_data()
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info("Saved processed CSV (%d rows) to %s", len(df), PROCESSED_DATA_PATH)


if __name__ == "__main__":
    main()
