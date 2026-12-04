"""Offline unit tests for stock_agent.forecast walk-forward validation and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_agent.forecast import (
    FEATURE_COLUMNS,
    ForecastReport,
    build_feature_frame,
    compute_forecast_metrics,
    walk_forward_evaluate,
)


def _synthetic_history(n_days: int = 160) -> pd.DataFrame:
    """Create a deterministic synthetic OHLCV DataFrame for offline testing."""
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
    t = np.arange(n_days, dtype=np.float64)
    close = 1000.0 + 0.8 * t + 12.0 * np.sin(t / 5.0)
    return pd.DataFrame(
        {
            "Open": close - 2.0,
            "High": close + 5.0,
            "Low": close - 5.0,
            "Close": close,
            "Volume": np.full(n_days, 1_000_000.0),
        },
        index=dates,
    )


def test_compute_forecast_metrics_exact_values() -> None:
    """RMSE, MAE, MAPE, and directional accuracy match hand-computed expectations."""
    prev = np.array([100.0, 100.0])
    actual = np.array([110.0, 90.0])
    pred = np.array([105.0, 95.0])  # errors: +5, -5 -> RMSE=5, MAE=5

    m = compute_forecast_metrics("Test", actual, pred, prev)
    assert m.rmse == pytest.approx(5.0)
    assert m.mae == pytest.approx(5.0)
    # |5/110| + |5/90| -> mean * 100
    expected_mape = ((5.0 / 110.0 + 5.0 / 90.0) / 2.0) * 100.0
    assert m.mape == pytest.approx(expected_mape, rel=1e-3)
    assert m.directional_accuracy == 100.0

    naive = compute_forecast_metrics("Naive", actual, prev, prev, is_naive=True)
    assert naive.directional_accuracy is None


def test_build_feature_frame_empty_and_valid() -> None:
    """build_feature_frame handles empty frames and produces clean stationary features."""
    assert build_feature_frame(pd.DataFrame()).empty

    df = _synthetic_history(80)
    feat = build_feature_frame(df)
    assert not feat.empty
    for col in FEATURE_COLUMNS:
        assert col in feat.columns
        assert not feat[col].isna().any()


def test_walk_forward_evaluate_runs_and_has_no_lookahead_leakage() -> None:
    """Walk-forward evaluation produces all 3 models and never leaks future test rows."""
    df_base = _synthetic_history(160)
    assert walk_forward_evaluate(df_base.iloc[:40], symbol="SHORT") is None

    report = walk_forward_evaluate(
        df_base,
        symbol="TEST",
        min_train_size=80,
        step_size=20,
        seq_len=8,
        epochs=5,
        seed=42,
    )
    assert isinstance(report, ForecastReport)
    assert report.folds >= 2
    assert report.test_points > 0
    assert list(report.predictions.columns) == ["Actual", "Naive", "Drift", "LSTM"]
    assert len(report.metrics) == 3
    assert report.metrics[0].name.startswith("Naive")
    assert report.metrics[0].directional_accuracy is None
    assert "educational benchmark only" in report.summary_note.lower()

    # Mutate far-future rows beyond the first test fold; fold 1 LSTM predictions must stay identical.
    df_mutated = df_base.copy()
    df_mutated.iloc[-10:, df_mutated.columns.get_loc("Close")] *= 2.5
    report_mutated = walk_forward_evaluate(
        df_mutated,
        symbol="TEST",
        min_train_size=80,
        step_size=20,
        seq_len=8,
        epochs=5,
        seed=42,
    )
    assert report_mutated is not None
    np.testing.assert_allclose(
        report.predictions["LSTM"].iloc[:20].to_numpy(),
        report_mutated.predictions["LSTM"].iloc[:20].to_numpy(),
        rtol=1e-6,
    )
