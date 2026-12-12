"""Exploratory Data Analysis (EDA) module for StockTrend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PLOTS_DIR, REGIME_LABELS, TREND_LABELS


def compute_eda_summary(df: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Compute descriptive statistics, class balance, correlations, and histograms."""
    valid = df.dropna(subset=["daily_return", "SMA", "EMA", "RSI", "volatility"]).copy()
    labeled = valid.dropna(subset=["actual_trend"]).copy()

    # Volatility regime cutoffs using training/historical terciles
    q33 = float(valid["volatility"].quantile(1 / 3))
    q66 = float(valid["volatility"].quantile(2 / 3))

    def _regime(v: float) -> str:
        if v <= q33:
            return "Low"
        if v <= q66:
            return "Medium"
        return "High"

    labeled["volatility_regime"] = labeled["volatility"].apply(_regime)

    trend_counts = {
        label: int((labeled["actual_trend"] == label).sum())
        for label in TREND_LABELS
    }
    regime_counts = {
        label: int((labeled["volatility_regime"] == label).sum())
        for label in REGIME_LABELS
    }

    # Return histogram (15 bins)
    rets_pct = labeled["daily_return"].to_numpy() * 100.0
    counts, bin_edges = np.histogram(rets_pct, bins=15)
    histogram = [
        {
            "bin_start": round(float(bin_edges[i]), 2),
            "bin_end": round(float(bin_edges[i + 1]), 2),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    corr_cols = ["close", "volume", "SMA", "EMA", "RSI", "volatility", "daily_return"]
    corr_df = valid[corr_cols].corr().round(3)
    correlations = {
        row: {col: float(corr_df.loc[row, col]) for col in corr_cols}
        for row in corr_cols
    }

    return {
        "ticker": ticker.upper(),
        "total_rows": int(len(df)),
        "usable_rows": int(len(labeled)),
        "date_start": str(df["Date"].iloc[0]),
        "date_end": str(df["Date"].iloc[-1]),
        "price_summary": {
            "latest_close": round(float(df["close"].iloc[-1]), 2),
            "min_close": round(float(df["close"].min()), 2),
            "max_close": round(float(df["close"].max()), 2),
            "mean_close": round(float(df["close"].mean()), 2),
            "total_return_pct": round(
                float((df["close"].iloc[-1] / df["close"].iloc[0] - 1.0) * 100.0), 2
            ),
        },
        "indicator_summary": {
            "mean_daily_return_pct": round(float(valid["daily_return"].mean() * 100.0), 4),
            "std_daily_return_pct": round(float(valid["daily_return"].std() * 100.0), 4),
            "annualized_volatility_pct": round(
                float(valid["daily_return"].std() * np.sqrt(252) * 100.0), 2
            ),
            "mean_rsi": round(float(valid["RSI"].mean()), 2),
            "latest_rsi": round(float(valid["RSI"].iloc[-1]), 2),
            "latest_sma": round(float(valid["SMA"].iloc[-1]), 2),
            "latest_ema": round(float(valid["EMA"].iloc[-1]), 2),
            "latest_volatility_pct": round(float(valid["volatility"].iloc[-1] * 100.0), 3),
        },
        "trend_distribution": trend_counts,
        "volatility_thresholds": {
            "low_max": round(q33, 6),
            "medium_max": round(q66, 6),
            "regime_counts": regime_counts,
        },
        "return_histogram": histogram,
        "correlations": correlations,
    }


def save_eda_plots(
    df: pd.DataFrame, ticker: str, output_dir: Path = PLOTS_DIR
) -> dict[str, str]:
    """Generate and save static matplotlib EDA charts for reports/presentations."""
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    valid = df.dropna(subset=["SMA", "EMA", "RSI", "volatility", "daily_return"]).copy()
    valid["dt"] = pd.to_datetime(valid["Date"])

    saved: dict[str, str] = {}

    # 1. Price + SMA + EMA chart
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(valid["dt"], valid["close"], label="Close Price", linewidth=1.4, color="#2563eb")
    ax.plot(valid["dt"], valid["SMA"], label="SMA (20)", linewidth=1.2, color="#f59e0b")
    ax.plot(valid["dt"], valid["EMA"], label="EMA (20)", linewidth=1.2, color="#10b981")
    ax.set_title(f"{ticker.upper()} Historical Price & Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price ($)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    price_path = output_dir / f"{ticker.upper()}_price_ma.png"
    fig.savefig(price_path, dpi=140)
    plt.close(fig)
    saved["price_ma"] = str(price_path)

    # 2. RSI + Volatility chart
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.plot(valid["dt"], valid["RSI"], color="#8b5cf6", linewidth=1.1)
    ax1.axhline(70, color="#ef4444", linestyle="--", linewidth=0.9, label="Overbought (70)")
    ax1.axhline(30, color="#10b981", linestyle="--", linewidth=0.9, label="Oversold (30)")
    ax1.set_title(f"{ticker.upper()} RSI (14) & Rolling Volatility (20)")
    ax1.set_ylabel("RSI")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    ax2.plot(valid["dt"], valid["volatility"] * 100.0, color="#f97316", linewidth=1.1)
    ax2.set_ylabel("Volatility (%)")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    ind_path = output_dir / f"{ticker.upper()}_rsi_volatility.png"
    fig.savefig(ind_path, dpi=140)
    plt.close(fig)
    saved["rsi_volatility"] = str(ind_path)

    return saved
