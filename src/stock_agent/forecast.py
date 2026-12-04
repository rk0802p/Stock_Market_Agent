"""Walk-forward time-series forecasting benchmark: PyTorch LSTM vs. baselines.

Evaluates next-day return prediction on historical OHLCV data using strict
expanding-window walk-forward validation with zero lookahead leakage.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stock_agent.history import add_indicators

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: tuple[str, ...] = (
    "log_return",
    "vol_5",
    "vol_20",
    "rsi_norm",
    "macd_norm",
)


@dataclass(frozen=True)
class ModelMetrics:
    """Out-of-sample error metrics for a single forecasting model."""

    name: str
    rmse: float
    mae: float
    mape: float
    directional_accuracy: float | None


@dataclass(frozen=True)
class ForecastReport:
    """Complete walk-forward evaluation report comparing LSTM against baselines."""

    symbol: str
    test_points: int
    folds: int
    predictions: pd.DataFrame
    metrics: tuple[ModelMetrics, ...]
    lstm_beats_naive: bool
    summary_note: str


def build_feature_frame(history_df: pd.DataFrame) -> pd.DataFrame:
    """Build stationary return/indicator features and next-day targets.

    Args:
        history_df: Historical OHLCV DataFrame containing at least ``Close``.

    Returns:
        DataFrame with ``FEATURE_COLUMNS``, ``current_close``, ``next_close``,
        and ``target_return``, with leading/trailing NaNs dropped.
    """
    if history_df.empty or "Close" not in history_df.columns:
        return pd.DataFrame()

    enriched = history_df if "RSI14" in history_df.columns else add_indicators(history_df)
    close = pd.to_numeric(enriched["Close"], errors="coerce")

    frame = pd.DataFrame(index=enriched.index)
    frame["current_close"] = close
    frame["next_close"] = close.shift(-1)
    frame["log_return"] = np.log(close / close.shift(1))
    frame["vol_5"] = frame["log_return"].rolling(window=5, min_periods=5).std()
    frame["vol_20"] = frame["log_return"].rolling(window=20, min_periods=20).std()
    frame["rsi_norm"] = (pd.to_numeric(enriched["RSI14"], errors="coerce") - 50.0) / 50.0
    frame["macd_norm"] = pd.to_numeric(enriched["MACD"], errors="coerce") / close.replace(
        0.0, float("nan")
    )
    frame["target_return"] = frame["log_return"].shift(-1)

    required = [*FEATURE_COLUMNS, "current_close", "next_close", "target_return"]
    return frame.dropna(subset=required).copy()


def compute_forecast_metrics(
    name: str,
    actual_close: np.ndarray,
    pred_close: np.ndarray,
    prev_close: np.ndarray,
    *,
    is_naive: bool = False,
) -> ModelMetrics:
    """Compute RMSE, MAE, MAPE (%), and Directional Accuracy (%) for predictions."""
    errors = actual_close - pred_close
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))

    nonzero = actual_close != 0.0
    if np.any(nonzero):
        mape = float(np.mean(np.abs(errors[nonzero] / actual_close[nonzero])) * 100.0)
    else:
        mape = 0.0

    if is_naive:
        dir_acc: float | None = None
    else:
        actual_dir = actual_close > prev_close
        pred_dir = pred_close > prev_close
        dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)

    return ModelMetrics(
        name=name,
        rmse=round(rmse, 4),
        mae=round(mae, 4),
        mape=round(mape, 4),
        directional_accuracy=round(dir_acc, 2) if dir_acc is not None else None,
    )


def _train_and_predict_lstm(
    x_train_seq: np.ndarray,
    y_train: np.ndarray,
    x_test_seq: np.ndarray,
    *,
    epochs: int,
    seed: int,
    hidden_size: int = 16,
    lr: float = 0.01,
) -> np.ndarray:
    """Train a compact PyTorch LSTM on standardized sequences and predict returns."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class _ReturnLSTM(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = _ReturnLSTM(x_train_seq.shape[-1], hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    x_t = torch.tensor(x_train_seq, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(x_t)
        loss = loss_fn(preds, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_t = torch.tensor(x_test_seq, dtype=torch.float32)
        raw_preds = model(test_t).cpu().numpy()

    return np.clip(raw_preds, -0.25, 0.25)


def _make_sequences(features: np.ndarray, start_idx: int, end_idx: int, seq_len: int) -> np.ndarray:
    """Build sliding sequences of length ``seq_len`` ending at each index in [start_idx, end_idx)."""
    return np.stack([features[i - seq_len + 1 : i + 1] for i in range(start_idx, end_idx)], axis=0)


def walk_forward_evaluate(
    history_df: pd.DataFrame,
    symbol: str = "STOCK",
    *,
    min_train_size: int = 100,
    step_size: int = 20,
    seq_len: int = 10,
    epochs: int = 15,
    seed: int = 42,
) -> ForecastReport | None:
    """Run expanding-window walk-forward validation for LSTM vs. baselines.

    Scalers are fit strictly on each training fold to prevent lookahead leakage.

    Args:
        history_df: Historical OHLCV DataFrame.
        symbol: Ticker symbol for labeling the report.
        min_train_size: Minimum rows in the initial training fold.
        step_size: Number of out-of-sample rows evaluated per fold.
        seq_len: Sequence lookback length for the LSTM.
        epochs: Training epochs per fold.
        seed: Random seed for reproducibility.

    Returns:
        ``ForecastReport`` or ``None`` if insufficient history rows exist.
    """
    frame = build_feature_frame(history_df)
    n_rows = len(frame)
    if n_rows < min_train_size + max(1, step_size // 2) or min_train_size <= seq_len:
        logger.info("Insufficient history (%d rows) for walk-forward evaluation of %s", n_rows, symbol)
        return None

    raw_features = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    targets = frame["target_return"].to_numpy(dtype=np.float64)
    current_close = frame["current_close"].to_numpy(dtype=np.float64)
    next_close = frame["next_close"].to_numpy(dtype=np.float64)
    dates = frame.index

    eval_dates: list[object] = []
    actual_list: list[float] = []
    prev_list: list[float] = []
    naive_list: list[float] = []
    drift_list: list[float] = []
    lstm_list: list[float] = []
    folds = 0

    for train_end in range(min_train_size, n_rows, step_size):
        test_end = min(train_end + step_size, n_rows)
        if test_end <= train_end:
            break

        # Fit scaler strictly on training fold [0 : train_end].
        train_slice = raw_features[:train_end]
        mean = train_slice.mean(axis=0)
        std = train_slice.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        scaled = (raw_features - mean) / std

        x_train_seq = _make_sequences(scaled, seq_len - 1, train_end, seq_len)
        y_train = targets[seq_len - 1 : train_end]
        x_test_seq = _make_sequences(scaled, train_end, test_end, seq_len)

        drift_mean = float(np.mean(y_train))
        lstm_pred_ret = _train_and_predict_lstm(
            x_train_seq,
            y_train,
            x_test_seq,
            epochs=epochs,
            seed=seed + folds,
        )

        for offset, idx in enumerate(range(train_end, test_end)):
            p_curr = float(current_close[idx])
            eval_dates.append(dates[idx])
            prev_list.append(p_curr)
            actual_list.append(float(next_close[idx]))
            naive_list.append(p_curr)
            drift_list.append(p_curr * math.exp(drift_mean))
            lstm_list.append(p_curr * math.exp(float(lstm_pred_ret[offset])))

        folds += 1

    if not actual_list:
        return None

    actual_arr = np.asarray(actual_list, dtype=np.float64)
    prev_arr = np.asarray(prev_list, dtype=np.float64)
    naive_arr = np.asarray(naive_list, dtype=np.float64)
    drift_arr = np.asarray(drift_list, dtype=np.float64)
    lstm_arr = np.asarray(lstm_list, dtype=np.float64)

    naive_m = compute_forecast_metrics(
        "Naive Persistence (t+1 = t)", actual_arr, naive_arr, prev_arr, is_naive=True
    )
    drift_m = compute_forecast_metrics("Rolling Drift", actual_arr, drift_arr, prev_arr)
    lstm_m = compute_forecast_metrics("PyTorch LSTM", actual_arr, lstm_arr, prev_arr)

    beats_naive = lstm_m.rmse < naive_m.rmse
    if beats_naive:
        summary_note = (
            f"PyTorch LSTM achieved lower RMSE ({lstm_m.rmse:.2f}) than Naive Persistence "
            f"({naive_m.rmse:.2f}) across {folds} walk-forward folds ({len(actual_arr)} test days). "
            "Educational benchmark only — not financial advice."
        )
    else:
        summary_note = (
            f"PyTorch LSTM RMSE ({lstm_m.rmse:.2f}) did NOT beat the Naive Persistence baseline "
            f"({naive_m.rmse:.2f}) across {folds} walk-forward folds ({len(actual_arr)} test days), "
            "which is expected when daily returns approximate a random walk. "
            "Educational benchmark only — not financial advice."
        )

    pred_df = pd.DataFrame(
        {
            "Actual": actual_arr,
            "Naive": naive_arr,
            "Drift": drift_arr,
            "LSTM": lstm_arr,
        },
        index=pd.Index(eval_dates, name="Date"),
    )

    return ForecastReport(
        symbol=symbol,
        test_points=len(actual_arr),
        folds=folds,
        predictions=pred_df,
        metrics=(naive_m, drift_m, lstm_m),
        lstm_beats_naive=beats_naive,
        summary_note=summary_note,
    )
