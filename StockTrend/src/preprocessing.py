"""Data cleaning, technical indicator engineering, and target labeling.

Incorporates modular trend, momentum, volume, and volatility indicators
(SMA, EMA, MACD, RSI, Stochastic %K/%D, ATR, Bollinger Bands, OBV, CMF, ADX)
without lookahead leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    EMA_WINDOW,
    RSI_WINDOW,
    SIDEWAYS_THRESHOLD,
    SMA_LONG_WINDOW,
    SMA_WINDOW,
    VOLATILITY_WINDOW,
)


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, deduplicate, sort chronologically, and clean missing OHLCV rows."""
    cleaned = df.copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Date"])
    cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    cleaned["volume"] = pd.to_numeric(cleaned["volume"], errors="coerce")

    # Forward-fill small gaps only after sorting chronologically; drop remaining nulls
    cleaned[price_cols] = cleaned[price_cols].ffill()
    cleaned["volume"] = cleaned["volume"].fillna(0).astype("int64")
    cleaned = cleaned.dropna(subset=price_cols)

    # Filter out non-positive price anomalies
    valid_prices = (cleaned[price_cols] > 0).all(axis=1)
    cleaned = cleaned.loc[valid_prices].copy()
    cleaned["Date"] = cleaned["Date"].dt.strftime("%Y-%m-%d")
    return cleaned.reset_index(drop=True)


def compute_rsi(close: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI) in range [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi


def _true_range(df: pd.DataFrame) -> pd.Series:
    """Compute True Range from high, low, and prior close."""
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def classify_trend(return_val: float, threshold: float = SIDEWAYS_THRESHOLD) -> str:
    """Map a percentage return to UP, DOWN, or SIDEWAYS."""
    if pd.isna(return_val):
        return "SIDEWAYS"
    if return_val > threshold:
        return "UP"
    if return_val < -threshold:
        return "DOWN"
    return "SIDEWAYS"


def compute_technical_indicators(
    df: pd.DataFrame, sideways_threshold: float = SIDEWAYS_THRESHOLD
) -> pd.DataFrame:
    """Compute core and advanced technical indicators plus non-leaking ML features.

    All predictive features on row `t` depend strictly on information available
    up to market close on day `t`. Target labels (`target_return`, `actual_trend`)
    reflect day `t+1` close-to-close movement.
    """
    enriched = clean_ohlcv(df)

    close = enriched["close"]
    high = enriched["high"]
    low = enriched["low"]
    volume = enriched["volume"]

    # Core returns & volatility
    enriched["daily_return"] = close.pct_change()
    enriched["log_return"] = np.log(close / close.shift(1))
    enriched["volatility"] = (
        enriched["daily_return"].rolling(window=VOLATILITY_WINDOW).std()
    )

    # Trend indicators: SMA, EMA, MACD
    enriched["SMA"] = close.rolling(window=SMA_WINDOW).mean()
    enriched["sma_50"] = close.rolling(window=SMA_LONG_WINDOW).mean()
    enriched["EMA"] = close.ewm(span=EMA_WINDOW, adjust=False).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    enriched["MACD"] = ema12 - ema26
    enriched["MACD_Signal"] = enriched["MACD"].ewm(span=9, adjust=False).mean()
    enriched["MACD_Hist"] = enriched["MACD"] - enriched["MACD_Signal"]

    # Momentum indicators: RSI, Stochastic %K/%D, ROC
    enriched["RSI"] = compute_rsi(close, window=RSI_WINDOW)
    low_14 = low.rolling(window=14).min()
    high_14 = high.rolling(window=14).max()
    sto_denom = (high_14 - low_14).replace(0.0, np.nan)
    enriched["Sto_K"] = 100.0 * (close - low_14) / sto_denom
    enriched["Sto_D"] = enriched["Sto_K"].rolling(window=3).mean()
    enriched["ROC_12"] = close.pct_change(periods=12)

    # Volatility indicators: ATR & Bollinger Bands (20, 2)
    tr = _true_range(enriched)
    enriched["ATR_14"] = tr.rolling(window=14).mean()
    bb_std = close.rolling(window=20).std()
    enriched["BB_Upper"] = enriched["SMA"] + 2.0 * bb_std
    enriched["BB_Lower"] = enriched["SMA"] - 2.0 * bb_std
    enriched["BB_Width"] = (enriched["BB_Upper"] - enriched["BB_Lower"]) / enriched["SMA"]
    bb_span = (enriched["BB_Upper"] - enriched["BB_Lower"]).replace(0.0, np.nan)
    enriched["bb_position"] = (close - enriched["BB_Lower"]) / bb_span

    # Volume indicators: OBV & Chaikin Money Flow (CMF-20)
    obv_step = np.sign(close.diff()).fillna(0.0) * volume
    enriched["OBV"] = obv_step.cumsum()
    obv_ma20 = enriched["OBV"].rolling(window=20).mean()
    enriched["obv_trend"] = (enriched["OBV"] - obv_ma20) / (obv_ma20.abs() + 1.0)

    hl_span = (high - low).replace(0.0, np.nan)
    mf_mult = (((close - low) - (high - close)) / hl_span).fillna(0.0)
    vol_sum20 = volume.rolling(window=20).sum().replace(0.0, np.nan)
    enriched["CMF_20"] = (mf_mult * volume).rolling(window=20).sum() / vol_sum20

    # Trend strength: ADX-14
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=enriched.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=enriched.index,
    )
    atr_safe = enriched["ATR_14"].replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.rolling(14).mean() / atr_safe)
    minus_di = 100.0 * (minus_dm.rolling(14).mean() / atr_safe)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    enriched["ADX_14"] = dx.rolling(14).mean()

    # Non-leaking stationary ML features for day t -> predict day t+1
    enriched["price_to_sma"] = (close - enriched["SMA"]) / enriched["SMA"]
    enriched["price_to_ema"] = (close - enriched["EMA"]) / enriched["EMA"]
    enriched["sma_ema_spread"] = (enriched["EMA"] - enriched["SMA"]) / enriched["SMA"]
    enriched["sma_trend_ratio"] = (
        enriched["SMA"] - enriched["sma_50"]
    ) / enriched["sma_50"]
    enriched["macd_norm"] = enriched["MACD_Hist"] / close
    enriched["atr_pct"] = enriched["ATR_14"] / close
    enriched["intraday_range"] = (high - low) / close
    enriched["close_open_pct"] = (close - enriched["open"]) / enriched["open"]
    vol_ma20 = volume.rolling(window=20).mean().replace(0.0, np.nan)
    enriched["volume_ratio"] = volume / vol_ma20
    enriched["ret_lag1"] = enriched["daily_return"]
    enriched["ret_lag2"] = enriched["daily_return"].shift(1)
    enriched["ret_lag3"] = enriched["daily_return"].shift(2)
    enriched["ret_lag5"] = close.pct_change(periods=5)
    enriched["rsi_centered"] = (enriched["RSI"] - 50.0) / 50.0
    enriched["sto_centered"] = (enriched["Sto_K"] - 50.0) / 50.0

    # Replace any numeric infinities cleanly without lookahead
    enriched = enriched.replace([np.inf, -np.inf], np.nan)

    # Target: next trading day return and 3-class trend
    enriched["target_return"] = close.shift(-1) / close - 1.0
    enriched["actual_trend"] = enriched["target_return"].apply(
        lambda x: classify_trend(x, sideways_threshold) if pd.notna(x) else None
    )
    return enriched
