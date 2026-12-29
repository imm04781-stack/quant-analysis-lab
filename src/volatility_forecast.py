"""Walk-forward comparison of short-term realized-volatility forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 5
ANNUALIZATION = np.sqrt(252)
FEATURE_COLUMNS = [
    "return_1d",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
    "return_lag_4",
    "return_lag_5",
    "absolute_return",
    "volatility_5d",
    "volatility_20d",
    "volatility_60d",
    "momentum_20d",
    "volume_change_1d",
]


def download_prices(ticker: str, start: str) -> pd.DataFrame:
    """Download adjusted daily OHLCV data and normalize yfinance columns."""
    prices = yf.download(
        ticker,
        start=start,
        auto_adjust=True,
        actions=False,
        progress=False,
        multi_level_index=False,
    )
    if prices.empty:
        raise ValueError(f"No market data returned for {ticker!r} from {start}.")

    if isinstance(prices.columns, pd.MultiIndex):
        # yfinance has used both (field, ticker) and (ticker, field) layouts.
        for level in range(prices.columns.nlevels):
            fields = set(prices.columns.get_level_values(level))
            if {"Close", "Volume"}.issubset(fields):
                prices.columns = prices.columns.get_level_values(level)
                break

    required = {"Close", "Volume"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {sorted(missing)}")

    result = prices.loc[:, ["Close", "Volume"]].copy()
    result = result.apply(pd.to_numeric, errors="coerce").dropna()
    result = result[~result.index.duplicated(keep="last")].sort_index()
    if len(result) < 300:
        raise ValueError("At least 300 daily observations are needed for this analysis.")
    return result


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Build features available at t and realized-volatility target after t."""
    close = prices["Close"]
    volume = prices["Volume"]
    returns = np.log(close).diff()

    frame = pd.DataFrame(index=prices.index)
    frame["return_1d"] = returns
    for lag in range(1, 6):
        frame[f"return_lag_{lag}"] = returns.shift(lag)
    frame["absolute_return"] = returns.abs()
    frame["volatility_5d"] = returns.rolling(5).std()
    frame["volatility_20d"] = returns.rolling(20).std()
    frame["volatility_60d"] = returns.rolling(60).std()
    frame["momentum_20d"] = close.pct_change(20)
    frame["volume_change_1d"] = np.log1p(volume).diff()

    future_returns = pd.concat(
        [returns.shift(-step) for step in range(1, HORIZON + 1)], axis=1
    )
    frame["target_vol_5d_ann"] = np.sqrt(
        future_returns.pow(2).mean(axis=1) * 252
    )
    frame["baseline_vol_20d_ann"] = frame["volatility_20d"] * ANNUALIZATION

    return (
        frame.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=FEATURE_COLUMNS + ["target_vol_5d_ann", "baseline_vol_20d_ann"])
        .sort_index()
    )


def score_forecasts(actual: pd.Series, forecast: pd.Series) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, forecast)),
        "rmse": float(np.sqrt(mean_squared_error(actual, forecast))),
        "r2": float(r2_score(actual, forecast)),
    }


def walk_forward_predictions(data: pd.DataFrame) -> pd.DataFrame:
    """Generate expanding-window predictions with a horizon-sized purge gap."""
    splitter = TimeSeriesSplit(n_splits=5, gap=HORIZON)
    forecasts: list[pd.DataFrame] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(data), start=1):
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(train[FEATURE_COLUMNS], train["target_vol_5d_ann"])

        forecasts.append(
            pd.DataFrame(
                {
                    "actual_vol_5d_ann": test["target_vol_5d_ann"],
                    "baseline_vol_20d_ann": test["baseline_vol_20d_ann"],
                    "ridge_vol_5d_ann": model.predict(test[FEATURE_COLUMNS]),
                    "fold": fold,
                },
                index=test.index,
            )
        )

    if not forecasts:
        raise ValueError("No walk-forward folds were created.")
    return pd.concat(forecasts).sort_index()


def save_outputs(predictions: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    actual = predictions["actual_vol_5d_ann"]

    for name, column in [
        ("20-session volatility baseline", "baseline_vol_20d_ann"),
        ("Ridge regression", "ridge_vol_5d_ann"),
    ]:
        metrics.append({"model": name, **score_forecasts(actual, predictions[column])})

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(output_dir / "volatility_forecast_metrics.csv", index=False)
    predictions.to_csv(output_dir / "volatility_forecast_predictions.csv", index_label="date")

    plot_data = predictions.tail(252)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(plot_data.index, plot_data["actual_vol_5d_ann"], label="Actual next-5-session volatility", linewidth=1.2)
    ax.plot(plot_data.index, plot_data["baseline_vol_20d_ann"], label="20-session baseline", alpha=0.85)
    ax.plot(plot_data.index, plot_data["ridge_vol_5d_ann"], label="Ridge regression", alpha=0.85)
    ax.set_title("Walk-forward five-session realized-volatility forecasts")
    ax.set_ylabel("Annualized volatility")
    ax.set_xlabel("Forecast date")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "volatility_forecast.png", dpi=160)
    plt.close(fig)
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="SPY", help="Yahoo Finance ticker (default: SPY)")
    parser.add_argument("--start", default="2005-01-01", help="History start date (YYYY-MM-DD)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    prices = download_prices(args.ticker, args.start)
    data = build_dataset(prices)
    predictions = walk_forward_predictions(data)
    metrics = save_outputs(predictions, args.output_dir)

    print(f"Ticker: {args.ticker}")
    print(f"Data: {predictions.index.min().date()} through {predictions.index.max().date()}")
    print(f"Out-of-fold observations: {len(predictions)}")
    print(metrics.to_string(index=False))
    print(f"Saved outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
