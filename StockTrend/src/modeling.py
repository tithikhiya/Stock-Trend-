"""Machine learning training, multi-horizon trend prediction, and volatility research."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import (
    REGIME_LABELS,
    SIDEWAYS_THRESHOLD,
    TRAIN_SPLIT_RATIO,
    TREND_LABELS,
)
from src.preprocessing import classify_trend

FEATURE_COLUMNS = [
    "price_to_sma",
    "price_to_ema",
    "sma_ema_spread",
    "sma_trend_ratio",
    "macd_norm",
    "RSI",
    "rsi_centered",
    "sto_centered",
    "ROC_12",
    "BB_Width",
    "bb_position",
    "atr_pct",
    "ADX_14",
    "CMF_20",
    "obv_trend",
    "volatility",
    "intraday_range",
    "close_open_pct",
    "volume_ratio",
    "ret_lag1",
    "ret_lag2",
    "ret_lag3",
    "ret_lag5",
]

FORECAST_HORIZONS = [1, 3, 5, 10]


class _EncodedXGBClassifier:
    """Wrapper around XGBClassifier to map string trend labels cleanly."""

    def __init__(self) -> None:
        from xgboost import XGBClassifier  # type: ignore

        self._le = LabelEncoder()
        self._clf = XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=1,
        )
        self.classes_: np.ndarray = np.array(TREND_LABELS)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_EncodedXGBClassifier":
        y_enc = self._le.fit_transform(y)
        self.classes_ = np.array(list(self._le.classes_))
        self._clf.fit(X, y_enc)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._clf.predict(X)
        return self._le.inverse_transform(preds)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._clf.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self._clf.feature_importances_


def _build_classifiers() -> dict[str, Any]:
    """Construct Logistic Regression, Random Forest, and XGBoost (or GBDT)."""
    models: dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=7,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
    }

    try:
        import xgboost  # noqa: F401

        models["XGBoost"] = _EncodedXGBClassifier()
    except ImportError:
        models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )

    return models


@dataclass
class ModelingOutput:
    """Outputs from training, multi-horizon forecasting, and volatility evaluation."""

    predictions_df: pd.DataFrame
    model_metrics: dict[str, dict[str, Any]]
    volatility_analysis: dict[str, Any]
    next_day_forecast: dict[str, Any]
    multi_horizon_forecast: list[dict[str, Any]]
    forecast_trajectory: list[dict[str, Any]]
    signal_drivers: list[dict[str, str]]
    latest_feature_snapshot: dict[str, float]
    split_info: dict[str, Any]


def _assign_volatility_regime(vol: float, q33: float, q66: float) -> str:
    """Map rolling volatility to Low, Medium, or High regime."""
    if vol <= q33:
        return "Low"
    if vol <= q66:
        return "Medium"
    return "High"


def _compute_classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> dict[str, Any]:
    """Calculate Accuracy, Precision, Recall, F1-score, and Confusion Matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(
        precision_score(
            y_true, y_pred, labels=TREND_LABELS, average="macro", zero_division=0
        )
    )
    rec_macro = float(
        recall_score(
            y_true, y_pred, labels=TREND_LABELS, average="macro", zero_division=0
        )
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=TREND_LABELS, average="macro", zero_division=0)
    )
    f1_weighted = float(
        f1_score(
            y_true, y_pred, labels=TREND_LABELS, average="weighted", zero_division=0
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=TREND_LABELS).tolist()
    report = classification_report(
        y_true, y_pred, labels=TREND_LABELS, output_dict=True, zero_division=0
    )

    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1_score": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in TREND_LABELS
    }

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "confusion_matrix": {
            "labels": TREND_LABELS,
            "matrix": cm,
        },
        "per_class": per_class,
        "test_samples": int(len(y_true)),
    }


def _evaluate_by_volatility_regime(
    preds_df: pd.DataFrame, model_names: list[str]
) -> dict[str, Any]:
    """Research Gap Evaluation: Measure accuracy & F1 across volatility regimes."""
    by_model: dict[str, dict[str, Any]] = {}
    for model_name in model_names:
        sub_model = preds_df[preds_df["model"] == model_name]
        regimes_out: dict[str, Any] = {}
        for regime in REGIME_LABELS:
            bucket = sub_model[sub_model["volatility_regime"] == regime]
            if bucket.empty:
                regimes_out[regime] = {
                    "samples": 0,
                    "accuracy": None,
                    "f1_macro": None,
                    "f1_weighted": None,
                    "mean_volatility_pct": None,
                }
                continue
            acc = float(accuracy_score(bucket["actual_trend"], bucket["predicted_trend"]))
            f1_m = float(
                f1_score(
                    bucket["actual_trend"],
                    bucket["predicted_trend"],
                    labels=TREND_LABELS,
                    average="macro",
                    zero_division=0,
                )
            )
            f1_w = float(
                f1_score(
                    bucket["actual_trend"],
                    bucket["predicted_trend"],
                    labels=TREND_LABELS,
                    average="weighted",
                    zero_division=0,
                )
            )
            regimes_out[regime] = {
                "samples": int(len(bucket)),
                "accuracy": round(acc, 4),
                "f1_macro": round(f1_m, 4),
                "f1_weighted": round(f1_w, 4),
                "mean_volatility_pct": round(float(bucket["volatility"].mean() * 100.0), 3),
            }
        by_model[model_name] = regimes_out

    findings: list[str] = []
    for model_name in model_names:
        low_acc = by_model[model_name]["Low"]["accuracy"]
        high_acc = by_model[model_name]["High"]["accuracy"]
        if low_acc is not None and high_acc is not None:
            diff_pp = round((low_acc - high_acc) * 100.0, 2)
            direction = "higher" if diff_pp >= 0 else "lower"
            findings.append(
                f"{model_name}: Low-volatility accuracy ({low_acc:.1%}) is {abs(diff_pp):.2f} pp "
                f"{direction} than High-volatility accuracy ({high_acc:.1%})."
            )

    return {
        "by_model": by_model,
        "findings": findings,
        "research_question": (
            "How does market volatility affect the accuracy of machine-learning-based "
            "short-term stock trend prediction using historical price and technical indicators?"
        ),
    }


def _extract_signal_drivers(latest_row: pd.Series) -> list[dict[str, str]]:
    """Summarize the key technical indicators driving the current prediction."""
    drivers: list[dict[str, str]] = []

    p_sma = float(latest_row["price_to_sma"])
    drivers.append(
        {
            "indicator": "Price vs SMA-20",
            "value": f"{p_sma * 100:+.2f}%",
            "stance": "UP" if p_sma > 0.005 else ("DOWN" if p_sma < -0.005 else "SIDEWAYS"),
            "meaning": (
                "Trading above 20-day average (uptrend support)"
                if p_sma > 0.005
                else (
                    "Trading below 20-day average (downtrend pressure)"
                    if p_sma < -0.005
                    else "Near 20-day average (consolidation)"
                )
            ),
        }
    )

    rsi = float(latest_row["RSI"])
    drivers.append(
        {
            "indicator": "RSI (14)",
            "value": f"{rsi:.1f}",
            "stance": "DOWN" if rsi >= 70 else ("UP" if rsi <= 30 else ("UP" if rsi >= 55 else "SIDEWAYS")),
            "meaning": (
                "Overbought zone (>70, pullback risk)"
                if rsi >= 70
                else (
                    "Oversold zone (<30, rebound potential)"
                    if rsi <= 30
                    else (
                        "Positive momentum (55-70)"
                        if rsi >= 55
                        else "Neutral momentum range"
                    )
                )
            ),
        }
    )

    macd_n = float(latest_row["macd_norm"])
    drivers.append(
        {
            "indicator": "MACD Histogram",
            "value": f"{macd_n * 100:+.3f}%",
            "stance": "UP" if macd_n > 0.0005 else ("DOWN" if macd_n < -0.0005 else "SIDEWAYS"),
            "meaning": (
                "Bullish MACD crossover momentum"
                if macd_n > 0.0005
                else (
                    "Bearish MACD downward momentum"
                    if macd_n < -0.0005
                    else "Flat MACD signal"
                )
            ),
        }
    )

    bb_pos = float(latest_row["bb_position"])
    drivers.append(
        {
            "indicator": "Bollinger Band Position",
            "value": f"{bb_pos * 100:.0f}%",
            "stance": "UP" if bb_pos > 0.65 else ("DOWN" if bb_pos < 0.35 else "SIDEWAYS"),
            "meaning": (
                "Near upper Bollinger Band (strong trend / stretched)"
                if bb_pos > 0.65
                else (
                    "Near lower Bollinger Band (weakness / oversold)"
                    if bb_pos < 0.35
                    else "Mid-band range (balanced)"
                )
            ),
        }
    )

    adx = float(latest_row["ADX_14"])
    drivers.append(
        {
            "indicator": "ADX-14 Trend Strength",
            "value": f"{adx:.1f}",
            "stance": "UP" if adx >= 25 else "SIDEWAYS",
            "meaning": (
                "Strong directional trend active (>=25)"
                if adx >= 25
                else "Weak or range-bound trend (<25)"
            ),
        }
    )
    return drivers


def _forecast_for_horizon(
    feature_ready: pd.DataFrame,
    X_latest: pd.DataFrame,
    latest_close: float,
    latest_vol: float,
    horizon_days: int,
    base_sideways_threshold: float,
) -> dict[str, Any]:
    """Train direct horizon-h classifiers + regressor to predict h trading days ahead."""
    horizon_df = feature_ready.copy()
    horizon_df["h_ret"] = horizon_df["close"].shift(-horizon_days) / horizon_df["close"] - 1.0
    # Scale sideways band with sqrt(horizon) to match random-walk volatility scaling
    h_threshold = base_sideways_threshold * float(np.sqrt(horizon_days))
    horizon_df["h_trend"] = horizon_df["h_ret"].apply(
        lambda x: classify_trend(x, h_threshold) if pd.notna(x) else None
    )
    supervised_h = horizon_df.dropna(subset=["h_trend", "h_ret"])

    X_full = supervised_h[FEATURE_COLUMNS]
    y_full = supervised_h["h_trend"]

    by_model: dict[str, Any] = {}
    ensemble_probs = {cls: 0.0 for cls in TREND_LABELS}

    fitted_models = _build_classifiers()
    for model_name, estimator in fitted_models.items():
        estimator.fit(X_full, y_full)
        pred_label = str(estimator.predict(X_latest)[0])
        probs = estimator.predict_proba(X_latest)[0]
        class_order = list(estimator.classes_)
        prob_dict = {
            cls: round(float(probs[idx]), 4) for idx, cls in enumerate(class_order)
        }
        for cls in TREND_LABELS:
            prob_dict.setdefault(cls, 0.0)
            ensemble_probs[cls] += prob_dict[cls]
        by_model[model_name] = {
            "predicted_trend": pred_label,
            "confidence": round(float(max(probs)), 4),
            "probabilities": prob_dict,
        }

    n_models = max(1, len(fitted_models))
    ensemble_probs = {
        cls: round(val / n_models, 4) for cls, val in ensemble_probs.items()
    }
    consensus_trend = max(TREND_LABELS, key=lambda c: ensemble_probs[c])
    consensus_conf = ensemble_probs[consensus_trend]

    # Direct Ridge return forecast + sqrt(h)*sigma uncertainty band
    reg_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=8.0))])
    reg_pipe.fit(X_full, supervised_h["h_ret"])
    max_cap = 0.08 * float(np.sqrt(horizon_days))
    expected_ret = float(np.clip(reg_pipe.predict(X_latest)[0], -max_cap, max_cap))

    # Align subtle directional nudge if classifier consensus is decisive and regressor is near 0
    if abs(expected_ret) < 0.0015 and consensus_trend != "SIDEWAYS":
        sign = 1.0 if consensus_trend == "UP" else -1.0
        expected_ret = sign * h_threshold * 0.75

    sigma_h = latest_vol * float(np.sqrt(horizon_days))
    projected_mid = latest_close * (1.0 + expected_ret)
    projected_low = max(0.01, latest_close * (1.0 + expected_ret - sigma_h))
    projected_high = latest_close * (1.0 + expected_ret + sigma_h)

    return {
        "horizon_days": horizon_days,
        "label": "Next trading day" if horizon_days == 1 else f"{horizon_days} trading days",
        "sideways_band_pct": round(h_threshold * 100.0, 2),
        "consensus_trend": consensus_trend,
        "consensus_confidence": round(consensus_conf, 4),
        "ensemble_probabilities": ensemble_probs,
        "expected_return_pct": round(expected_ret * 100.0, 2),
        "projected_price_band": {
            "low": round(projected_low, 2),
            "mid": round(projected_mid, 2),
            "high": round(projected_high, 2),
        },
        "by_model": by_model,
    }


def _build_forecast_trajectory(
    latest_date: str,
    latest_close: float,
    multi_horizon: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Interpolate a smooth 10-trading-day forecast curve from anchor horizons."""
    anchors = {0: {"low": latest_close, "mid": latest_close, "high": latest_close, "trend": "ANCHOR"}}
    for item in multi_horizon:
        anchors[item["horizon_days"]] = {
            **item["projected_price_band"],
            "trend": item["consensus_trend"],
        }

    sorted_days = sorted(anchors.keys())
    trajectory: list[dict[str, Any]] = []
    start_ts = pd.Timestamp(latest_date)
    future_bdays = pd.bdate_range(start=start_ts, periods=11)

    for day_idx in range(0, 11):
        # Linearly interpolate between surrounding anchor horizons
        lower_d = max(d for d in sorted_days if d <= day_idx)
        upper_d = min(d for d in sorted_days if d >= day_idx)
        if lower_d == upper_d:
            pt = anchors[lower_d]
            low_v, mid_v, high_v = pt["low"], pt["mid"], pt["high"]
            trend_v = pt["trend"]
        else:
            alpha = (day_idx - lower_d) / (upper_d - lower_d)
            p0, p1 = anchors[lower_d], anchors[upper_d]
            low_v = p0["low"] + alpha * (p1["low"] - p0["low"])
            mid_v = p0["mid"] + alpha * (p1["mid"] - p0["mid"])
            high_v = p0["high"] + alpha * (p1["high"] - p0["high"])
            trend_v = p1["trend"]

        trajectory.append(
            {
                "day_offset": day_idx,
                "date": future_bdays[day_idx].strftime("%Y-%m-%d"),
                "low": round(float(low_v), 2),
                "mid": round(float(mid_v), 2),
                "high": round(float(high_v), 2),
                "trend": trend_v,
            }
        )
    return trajectory


def predict_custom_scenario(
    enriched_df: pd.DataFrame,
    scenario: dict[str, float],
    sideways_threshold: float = SIDEWAYS_THRESHOLD,
) -> dict[str, Any]:
    """Predict next-day and 5-day trend for user-edited market indicator values."""
    feature_ready = enriched_df.dropna(subset=FEATURE_COLUMNS).copy()
    latest = feature_ready.iloc[[-1]].copy()

    close_val = float(scenario.get("close", latest["close"].iloc[0]))
    sma_20 = float(scenario.get("sma_20", latest["SMA"].iloc[0]))
    ema_20 = float(scenario.get("ema_20", latest["EMA"].iloc[0]))
    rsi_val = float(scenario.get("rsi", latest["RSI"].iloc[0]))
    vol_pct = float(scenario.get("volatility_pct", latest["volatility"].iloc[0] * 100.0))
    daily_ret_pct = float(
        scenario.get("daily_return_pct", latest["daily_return"].iloc[0] * 100.0)
    )
    volume_ratio = float(scenario.get("volume_ratio", latest["volume_ratio"].iloc[0]))
    macd_norm_pct = float(
        scenario.get("macd_norm_pct", latest["macd_norm"].iloc[0] * 100.0)
    )

    custom_row = latest.copy()
    custom_row["close"] = close_val
    custom_row["price_to_sma"] = (close_val - sma_20) / max(0.01, sma_20)
    custom_row["price_to_ema"] = (close_val - ema_20) / max(0.01, ema_20)
    custom_row["sma_ema_spread"] = (ema_20 - sma_20) / max(0.01, sma_20)
    custom_row["RSI"] = np.clip(rsi_val, 0.0, 100.0)
    custom_row["rsi_centered"] = (custom_row["RSI"] - 50.0) / 50.0
    custom_row["volatility"] = max(0.001, vol_pct / 100.0)
    custom_row["ret_lag1"] = daily_ret_pct / 100.0
    custom_row["volume_ratio"] = max(0.05, volume_ratio)
    custom_row["macd_norm"] = macd_norm_pct / 100.0

    X_custom = custom_row[FEATURE_COLUMNS]
    vol_val = float(custom_row["volatility"].iloc[0])

    h1 = _forecast_for_horizon(
        feature_ready, X_custom, close_val, vol_val, 1, sideways_threshold
    )
    h5 = _forecast_for_horizon(
        feature_ready, X_custom, close_val, vol_val, 5, sideways_threshold
    )

    return {
        "input_close": round(close_val, 2),
        "horizon_1d": h1,
        "horizon_5d": h5,
        "signal_drivers": _extract_signal_drivers(custom_row.iloc[0]),
    }


def train_and_evaluate_models(
    enriched_df: pd.DataFrame,
    ticker: str,
    train_ratio: float = TRAIN_SPLIT_RATIO,
    sideways_threshold: float = SIDEWAYS_THRESHOLD,
) -> ModelingOutput:
    """Train classifiers chronologically, evaluate, and produce multi-horizon predictions."""
    feature_ready = enriched_df.dropna(subset=FEATURE_COLUMNS).copy()
    supervised = feature_ready.dropna(subset=["actual_trend", "target_return"]).copy()

    if len(supervised) < 100:
        raise ValueError(
            f"Insufficient usable trading days ({len(supervised)}) to train models safely."
        )

    split_idx = int(len(supervised) * train_ratio)
    train_df = supervised.iloc[:split_idx].copy()
    test_df = supervised.iloc[split_idx:].copy()

    # Fit volatility regime thresholds strictly on training window to prevent leakage
    q33 = float(train_df["volatility"].quantile(1 / 3))
    q66 = float(train_df["volatility"].quantile(2 / 3))
    test_df["volatility_regime"] = test_df["volatility"].apply(
        lambda v: _assign_volatility_regime(float(v), q33, q66)
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["actual_trend"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["actual_trend"]

    models = _build_classifiers()
    prediction_frames: list[pd.DataFrame] = []
    model_metrics: dict[str, dict[str, Any]] = {}

    for model_name, estimator in models.items():
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        probs = estimator.predict_proba(X_test)
        class_order = list(estimator.classes_)

        prob_map = {cls: probs[:, idx] for idx, cls in enumerate(class_order)}
        prob_down = prob_map.get("DOWN", np.zeros(len(test_df)))
        prob_sideways = prob_map.get("SIDEWAYS", np.zeros(len(test_df)))
        prob_up = prob_map.get("UP", np.zeros(len(test_df)))
        confidence = probs.max(axis=1)

        metrics = _compute_classification_metrics(y_test, y_pred)

        if model_name == "Logistic Regression":
            coef = estimator.named_steps["clf"].coef_
            importances = np.mean(np.abs(coef), axis=0)
            total = importances.sum()
            if total > 0:
                importances = importances / total
        else:
            importances = estimator.feature_importances_

        top_features = sorted(
            [
                {"feature": feat, "importance": round(float(imp), 4)}
                for feat, imp in zip(FEATURE_COLUMNS, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )[:6]
        metrics["top_features"] = top_features
        model_metrics[model_name] = metrics

        pred_df = pd.DataFrame(
            {
                "Date": test_df["Date"].values,
                "ticker": ticker.upper(),
                "predicted_trend": y_pred,
                "actual_trend": y_test.values,
                "model": model_name,
                "confidence": np.round(confidence, 4),
                "prob_down": np.round(prob_down, 4),
                "prob_sideways": np.round(prob_sideways, 4),
                "prob_up": np.round(prob_up, 4),
                "volatility": np.round(test_df["volatility"].values, 6),
                "volatility_regime": test_df["volatility_regime"].values,
                "actual_return": np.round(test_df["target_return"].values, 6),
            }
        )
        prediction_frames.append(pred_df)

    all_preds_df = pd.concat(prediction_frames, ignore_index=True)
    volatility_analysis = _evaluate_by_volatility_regime(
        all_preds_df, list(models.keys())
    )
    volatility_analysis["thresholds"] = {
        "low_max": round(q33, 6),
        "medium_max": round(q66, 6),
    }

    # Multi-horizon forward trend forecasts (+1, +3, +5, +10 trading days)
    latest_row = feature_ready.iloc[[-1]]
    latest_date = str(latest_row["Date"].iloc[0])
    latest_close = float(latest_row["close"].iloc[0])
    latest_vol = float(latest_row["volatility"].iloc[0])
    latest_regime = _assign_volatility_regime(latest_vol, q33, q66)
    X_latest = latest_row[FEATURE_COLUMNS]

    multi_horizon_forecast = [
        _forecast_for_horizon(
            feature_ready,
            X_latest,
            latest_close,
            latest_vol,
            h,
            sideways_threshold,
        )
        for h in FORECAST_HORIZONS
    ]
    forecast_trajectory = _build_forecast_trajectory(
        latest_date, latest_close, multi_horizon_forecast
    )
    signal_drivers = _extract_signal_drivers(latest_row.iloc[0])

    best_model = max(
        model_metrics.keys(),
        key=lambda m: (model_metrics[m]["f1_macro"], model_metrics[m]["accuracy"]),
    )

    h1 = multi_horizon_forecast[0]
    primary_1d = h1["by_model"][best_model]

    next_day_forecast = {
        "ticker": ticker.upper(),
        "as_of_date": latest_date,
        "latest_close": round(latest_close, 2),
        "horizon": "Next trading day",
        "primary_model": best_model,
        "predicted_trend": primary_1d["predicted_trend"],
        "confidence": primary_1d["confidence"],
        "probabilities": primary_1d["probabilities"],
        "consensus_trend": h1["consensus_trend"],
        "consensus_confidence": h1["consensus_confidence"],
        "ensemble_probabilities": h1["ensemble_probabilities"],
        "expected_return_pct": h1["expected_return_pct"],
        "projected_price_band": h1["projected_price_band"],
        "current_volatility_pct": round(latest_vol * 100.0, 3),
        "current_volatility_regime": latest_regime,
        "by_model": h1["by_model"],
        "uncertainty_notice": (
            "Historical price and technical-indicator models quantify statistical momentum "
            "and volatility regimes, but cannot anticipate breaking news, earnings surprises, "
            "geopolitical shocks, or sudden liquidity events. Treat outputs as analytical "
            "insights, not guaranteed investment advice."
        ),
    }

    latest_feature_snapshot = {
        "close": round(latest_close, 2),
        "sma_20": round(float(latest_row["SMA"].iloc[0]), 2),
        "ema_20": round(float(latest_row["EMA"].iloc[0]), 2),
        "rsi": round(float(latest_row["RSI"].iloc[0]), 2),
        "volatility_pct": round(latest_vol * 100.0, 2),
        "daily_return_pct": round(float(latest_row["daily_return"].iloc[0]) * 100.0, 2),
        "volume_ratio": round(float(latest_row["volume_ratio"].iloc[0]), 2),
        "macd_norm_pct": round(float(latest_row["macd_norm"].iloc[0]) * 100.0, 3),
    }

    split_info = {
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_start": str(train_df["Date"].iloc[0]),
        "train_end": str(train_df["Date"].iloc[-1]),
        "test_start": str(test_df["Date"].iloc[0]),
        "test_end": str(test_df["Date"].iloc[-1]),
    }

    return ModelingOutput(
        predictions_df=all_preds_df,
        model_metrics=model_metrics,
        volatility_analysis=volatility_analysis,
        next_day_forecast=next_day_forecast,
        multi_horizon_forecast=multi_horizon_forecast,
        forecast_trajectory=forecast_trajectory,
        signal_drivers=signal_drivers,
        latest_feature_snapshot=latest_feature_snapshot,
        split_info=split_info,
    )
