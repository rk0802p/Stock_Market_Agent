"""Data processing, schema validation, and caching for NIFTY 50 payloads."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from stock_agent.config import (
    DATA_DIR,
    INDEX_SYMBOL,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    SAMPLE_DATA_PATH,
)
from stock_agent.scraper import NSEFetchError, fetch_nifty50

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("symbol", "lastPrice", *NUMERIC_COLUMNS)
TEXT_COLUMNS: tuple[str, ...] = ("symbol", "companyName", "industry")


class SchemaValidationError(ValueError):
    """Raised when a NIFTY 50 payload does not match the expected structure."""


@dataclass(frozen=True)
class NiftySnapshot:
    """Parsed NIFTY 50 snapshot with separated index row and metadata."""

    stocks: pd.DataFrame
    index_summary: dict[str, Any] | None
    timestamp: str | None
    source: str
    fallback_reason: str | None = None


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


def _normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized fields from a single NSE constituent or index record."""
    raw_meta = record.get("meta")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    return {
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


def _empty_stocks_dataframe() -> pd.DataFrame:
    """Create an empty DataFrame with explicit stock schema dtypes."""
    columns: dict[str, pd.Series] = {
        col: pd.Series(dtype="object") for col in TEXT_COLUMNS
    }
    for col in NUMERIC_COLUMNS:
        columns[col] = pd.Series(dtype="float64")
    return pd.DataFrame(columns)


def parse_nifty_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Validate and parse a raw NSE NIFTY 50 payload into a typed DataFrame.

    Separates the ``NIFTY 50`` index row into ``df.attrs["index_summary"]``
    and preserves ``payload.get("timestamp")`` in ``df.attrs["timestamp"]``.
    Invalid rows missing ``symbol`` or numeric ``lastPrice`` are dropped.

    Args:
        payload: Raw JSON dictionary containing a ``data`` list.

    Returns:
        DataFrame of constituent stocks with explicit dtypes and metadata.

    Raises:
        SchemaValidationError: If ``payload`` is not a dict or lacks a ``data`` list.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise SchemaValidationError("Payload must be a JSON object with a 'data' list.")

    timestamp = payload.get("timestamp")
    records = payload["data"]

    if not records:
        df = _empty_stocks_dataframe()
        df.attrs["timestamp"] = timestamp
        df.attrs["index_summary"] = None
        return df

    formatted_rows = [
        _normalize_record(rec) for rec in records if isinstance(rec, dict)
    ]
    if not formatted_rows:
        df = _empty_stocks_dataframe()
        df.attrs["timestamp"] = timestamp
        df.attrs["index_summary"] = None
        return df

    df = pd.DataFrame(formatted_rows)

    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = None

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Drop invalid rows lacking a valid symbol or lastPrice.
    valid_symbol = df["symbol"].notna() & (df["symbol"].astype(str).str.strip() != "")
    valid_price = df["lastPrice"].notna()
    invalid_count = int((~(valid_symbol & valid_price)).sum())
    if invalid_count > 0:
        logger.warning("Dropped %d invalid row(s) missing symbol or lastPrice", invalid_count)
        df = df[valid_symbol & valid_price].copy()

    # Separate NIFTY 50 index row from constituent stocks.
    index_summary: dict[str, Any] | None = None
    index_mask = df["symbol"] == INDEX_SYMBOL
    if index_mask.any():
        index_summary = df[index_mask].iloc[0].to_dict()
        df = df[~index_mask].copy()

    df = df.reset_index(drop=True)
    df.attrs["timestamp"] = timestamp
    df.attrs["index_summary"] = index_summary
    return df


def _sanitize_timestamp(timestamp: str | None) -> str:
    """Convert an NSE timestamp string into a filesystem-safe suffix."""
    if not timestamp:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", timestamp.strip()).strip("_")
    return cleaned or datetime.now().strftime("%Y%m%d_%H%M%S")


def cache_snapshot(payload: dict[str, Any], cache_dir: Path = DATA_DIR) -> Path:
    """Write a raw NSE payload to ``cache_dir`` using its snapshot timestamp.

    Args:
        payload: Raw NIFTY 50 JSON dictionary.
        cache_dir: Directory where cached snapshots are stored.

    Returns:
        Path to the written cache file.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = _sanitize_timestamp(payload.get("timestamp"))
    target = cache_dir / f"nifty50_{suffix}.json"
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Cached NIFTY 50 snapshot to %s", target)
    return target


def get_latest_cached_file(cache_dir: Path = DATA_DIR) -> Path | None:
    """Return the most recently modified cached NIFTY 50 JSON file, if any."""
    if not cache_dir.exists():
        return None
    candidates = sorted(
        cache_dir.glob("nifty50_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    if RAW_DATA_PATH.exists():
        return RAW_DATA_PATH
    return None


def load_nifty_snapshot(
    *,
    prefer_live: bool = False,
    cache_dir: Path = DATA_DIR,
    sample_path: Path = SAMPLE_DATA_PATH,
) -> NiftySnapshot:
    """Load a NIFTY 50 snapshot with live fetch, cache, and sample fallback.

    Args:
        prefer_live: When True, attempt a live NSE fetch first.
        cache_dir: Directory containing timestamped cache files.
        sample_path: Bundled sample fixture path used as final fallback.

    Returns:
        ``NiftySnapshot`` with constituent DataFrame, index summary, timestamp,
        source (``"live"``, ``"cache"``, or ``"sample"``), and optional fallback reason.
    """
    fallback_reason: str | None = None

    if prefer_live:
        try:
            payload = fetch_nifty50()
            cache_snapshot(payload, cache_dir=cache_dir)
            df = parse_nifty_payload(payload)
            return NiftySnapshot(
                stocks=df,
                index_summary=df.attrs.get("index_summary"),
                timestamp=df.attrs.get("timestamp"),
                source="live",
            )
        except (NSEFetchError, SchemaValidationError) as exc:
            fallback_reason = str(exc)
            logger.warning("Live NSE fetch failed, falling back to cache/sample: %s", exc)

    cached_path = get_latest_cached_file(cache_dir)
    if cached_path is not None:
        try:
            payload = load_raw_json(cached_path)
            df = parse_nifty_payload(payload)
            return NiftySnapshot(
                stocks=df,
                index_summary=df.attrs.get("index_summary"),
                timestamp=df.attrs.get("timestamp"),
                source="cache",
                fallback_reason=fallback_reason,
            )
        except (OSError, ValueError, SchemaValidationError) as exc:
            logger.warning("Failed to load cached snapshot %s: %s", cached_path, exc)

    payload = load_raw_json(sample_path)
    df = parse_nifty_payload(payload)
    return NiftySnapshot(
        stocks=df,
        index_summary=df.attrs.get("index_summary"),
        timestamp=df.attrs.get("timestamp"),
        source="sample",
        fallback_reason=fallback_reason,
    )


def load_stock_data(json_path: Path | None = None) -> pd.DataFrame:
    """Load constituent stock data from an explicit JSON path, cache, or sample.

    Args:
        json_path: Optional explicit path to a raw JSON file.

    Returns:
        Parsed constituent DataFrame.
    """
    if json_path is not None and json_path.exists():
        payload = load_raw_json(json_path)
        return parse_nifty_payload(payload)
    return load_nifty_snapshot(prefer_live=False).stocks


def main() -> None:
    """CLI entry point to load the latest snapshot and export a CSV."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    snapshot = load_nifty_snapshot(prefer_live=False)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.stocks.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(
        "Saved processed CSV (%d stocks, source=%s) to %s",
        len(snapshot.stocks),
        snapshot.source,
        PROCESSED_DATA_PATH,
    )


if __name__ == "__main__":
    main()
