"""End-to-end StockTrend pipeline orchestrator and CLI entry point."""

from __future__ import annotations

import argparse
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DB_PATH,
    DEFAULT_TICKER,
    DEFAULT_YEARS,
    PLOTS_DIR,
    POWERBI_DIR,
    RAW_DATA_DIR,
    SIDEWAYS_THRESHOLD,
    SUPPORTED_TICKERS,
)
from src.data_collector import _normalize_ohlcv_df, collect_stock_data
from src.database import (
    export_powerbi_csvs,
    load_pipeline_metadata,
    query_table,
    save_pipeline_metadata,
    save_prediction_results,
    save_stock_prices,
    save_technical_indicators,
)
from src.eda import compute_eda_summary, save_eda_plots
from src.modeling import predict_custom_scenario, train_and_evaluate_models
from src.preprocessing import compute_technical_indicators


def _safe_round(val: Any, digits: int = 2) -> float | None:
    if val is None or val != val:
        return None
    return round(float(val), digits)


def _build_dashboard_payload(
    raw_df: pd.DataFrame,
    ticker: str,
    data_source: str,
    is_simulated: bool,
    sideways_threshold: float,
    generate_plots: bool,
    persist_to_db: bool,
    db_path: Path,
    powerbi_dir: Path,
    plots_dir: Path,
) -> dict[str, Any]:
    """Run indicator calculation, EDA, ML modeling, and optional DB/PowerBI export."""
    clean_ticker = ticker.strip().upper()
    enriched = compute_technical_indicators(raw_df, sideways_threshold=sideways_threshold)

    eda_summary = compute_eda_summary(enriched, clean_ticker)
    plot_paths: dict[str, str] = {}
    if generate_plots:
        plot_paths = save_eda_plots(enriched, clean_ticker, output_dir=plots_dir)

    modeling = train_and_evaluate_models(
        enriched, clean_ticker, sideways_threshold=sideways_threshold
    )

    prices_count = len(enriched)
    indicators_count = len(enriched)
    predictions_count = len(modeling.predictions_df)
    powerbi_exports: dict[str, str] = {}

    if persist_to_db:
        prices_count = save_stock_prices(enriched, clean_ticker, db_path=db_path)
        indicators_count = save_technical_indicators(
            enriched, clean_ticker, db_path=db_path
        )
        predictions_count = save_prediction_results(
            modeling.predictions_df, clean_ticker, db_path=db_path
        )
        powerbi_exports = export_powerbi_csvs(
            ticker=clean_ticker, db_path=db_path, export_dir=powerbi_dir
        )

    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    chart_df = enriched.tail(360).copy()
    series = [
        {
            "date": str(row.Date),
            "open": round(float(row.open), 2),
            "high": round(float(row.high), 2),
            "low": round(float(row.low), 2),
            "close": round(float(row.close), 2),
            "volume": int(row.volume),
            "sma": _safe_round(row.SMA, 2),
            "sma_50": _safe_round(row.sma_50, 2),
            "ema": _safe_round(row.EMA, 2),
            "bb_upper": _safe_round(row.BB_Upper, 2),
            "bb_lower": _safe_round(row.BB_Lower, 2),
            "macd": _safe_round(row.MACD, 3),
            "macd_signal": _safe_round(row.MACD_Signal, 3),
            "macd_hist": _safe_round(row.MACD_Hist, 3),
            "rsi": _safe_round(row.RSI, 2),
            "sto_k": _safe_round(row.Sto_K, 2),
            "adx": _safe_round(row.ADX_14, 2),
            "volatility": (
                None
                if row.volatility != row.volatility
                else round(float(row.volatility) * 100.0, 3)
            ),
            "daily_return": (
                None
                if row.daily_return != row.daily_return
                else round(float(row.daily_return) * 100.0, 3)
            ),
        }
        for row in chart_df.itertuples(index=False)
    ]

    recent_predictions = modeling.predictions_df.sort_values(
        ["Date", "model"], ascending=[False, True]
    ).head(150)

    payload: dict[str, Any] = {
        "ticker": clean_ticker,
        "company_name": SUPPORTED_TICKERS.get(clean_ticker, clean_ticker),
        "sdg_alignment": "SDG 8 - Decent Work and Economic Growth",
        "data_source": data_source,
        "is_simulated": is_simulated,
        "sideways_threshold_pct": round(sideways_threshold * 100.0, 2),
        "updated_at": updated_at,
        "database": {
            "path": str(db_path),
            "counts": {
                "Stock_Prices": prices_count,
                "Technical_Indicators": indicators_count,
                "Prediction_Results": predictions_count,
            },
        },
        "split_info": modeling.split_info,
        "next_day_forecast": modeling.next_day_forecast,
        "multi_horizon_forecast": modeling.multi_horizon_forecast,
        "forecast_trajectory": modeling.forecast_trajectory,
        "signal_drivers": modeling.signal_drivers,
        "latest_feature_snapshot": modeling.latest_feature_snapshot,
        "eda": eda_summary,
        "model_metrics": modeling.model_metrics,
        "volatility_analysis": modeling.volatility_analysis,
        "series": series,
        "recent_predictions": recent_predictions.to_dict(orient="records"),
        "exports": {
            "powerbi": powerbi_exports,
            "plots": plot_paths,
        },
    }

    if persist_to_db:
        save_pipeline_metadata(clean_ticker, payload, updated_at, db_path=db_path)

    return payload


def run_pipeline(
    ticker: str = DEFAULT_TICKER,
    years: int = DEFAULT_YEARS,
    sideways_threshold: float = SIDEWAYS_THRESHOLD,
    prefer_live: bool = True,
    generate_plots: bool = True,
    db_path: Path = DB_PATH,
    raw_dir: Path = RAW_DATA_DIR,
    powerbi_dir: Path = POWERBI_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Execute data collection, SQLite storage, EDA, ML evaluation, and exports."""
    clean_ticker = ticker.strip().upper()
    collection = collect_stock_data(
        ticker=clean_ticker, years=years, raw_dir=raw_dir, prefer_live=prefer_live
    )
    return _build_dashboard_payload(
        raw_df=collection.df,
        ticker=clean_ticker,
        data_source=collection.data_source,
        is_simulated=collection.is_simulated,
        sideways_threshold=sideways_threshold,
        generate_plots=generate_plots,
        persist_to_db=True,
        db_path=db_path,
        powerbi_dir=powerbi_dir,
        plots_dir=plots_dir,
    )


def predict_from_csv_text(
    csv_text: str,
    label: str = "CUSTOM_CSV",
    sideways_threshold: float = SIDEWAYS_THRESHOLD,
    persist_to_db: bool = True,
    db_path: Path = DB_PATH,
    powerbi_dir: Path = POWERBI_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Parse user-uploaded OHLCV CSV text and run the full StockTrend ML pipeline."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Uploaded CSV content is empty.")

    raw_df = pd.read_csv(io.StringIO(csv_text))
    normalized = _normalize_ohlcv_df(raw_df)
    if len(normalized) < 160:
        raise ValueError(
            f"CSV has {len(normalized)} rows; please provide at least 160 trading days "
            "for technical indicator warmup and chronological train/test evaluation."
        )

    safe_label = "".join(ch for ch in label.upper() if ch.isalnum() or ch in ("_", "-", "."))
    safe_label = (safe_label or "CUSTOM_CSV")[:18]

    return _build_dashboard_payload(
        raw_df=normalized,
        ticker=safe_label,
        data_source=f"Uploaded CSV ({safe_label})",
        is_simulated=False,
        sideways_threshold=sideways_threshold,
        generate_plots=False,
        persist_to_db=persist_to_db,
        db_path=db_path,
        powerbi_dir=powerbi_dir,
        plots_dir=plots_dir,
    )


def get_or_run_dashboard_data(
    ticker: str = DEFAULT_TICKER, db_path: Path = DB_PATH
) -> dict[str, Any]:
    """Return cached pipeline analytics from SQLite or run the pipeline if absent."""
    clean_ticker = ticker.strip().upper()
    cached = load_pipeline_metadata(clean_ticker, db_path=db_path)
    if cached is not None:
        return cached
    return run_pipeline(ticker=clean_ticker, db_path=db_path)


def get_table_preview(
    table_name: str,
    ticker: str = DEFAULT_TICKER,
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch recent rows from one of the SQLite tables."""
    return query_table(table_name=table_name, ticker=ticker, limit=limit, db_path=db_path)


def run_scenario_prediction(
    ticker: str = DEFAULT_TICKER,
    scenario: dict[str, float] | None = None,
    sideways_threshold: float = SIDEWAYS_THRESHOLD,
    raw_dir: Path = RAW_DATA_DIR,
) -> dict[str, Any]:
    """Run a custom What-If scenario prediction using a stock's historical dataset."""
    clean_ticker = ticker.strip().upper()
    collection = collect_stock_data(
        ticker=clean_ticker, years=DEFAULT_YEARS, raw_dir=raw_dir, prefer_live=False
    )
    enriched = compute_technical_indicators(
        collection.df, sideways_threshold=sideways_threshold
    )
    result = predict_custom_scenario(
        enriched, scenario or {}, sideways_threshold=sideways_threshold
    )
    result["ticker"] = clean_ticker
    return result


def main() -> None:
    """CLI entry point for running the StockTrend backend pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the StockTrend historical analytics & ML prediction pipeline."
    )
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Stock ticker (e.g., NVDA)")
    parser.add_argument("--years", type=int, default=DEFAULT_YEARS, help="Years of history")
    parser.add_argument(
        "--threshold",
        type=float,
        default=SIDEWAYS_THRESHOLD,
        help="Absolute daily return threshold for SIDEWAYS class (default 0.005)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live Yahoo Finance lookup and use cached CSV or calibrated fallback",
    )
    args = parser.parse_args()

    result = run_pipeline(
        ticker=args.ticker,
        years=args.years,
        sideways_threshold=args.threshold,
        prefer_live=not args.offline,
    )
    forecast = result["next_day_forecast"]
    print(f"=== StockTrend Pipeline Complete: {result['ticker']} ===")
    print(f"Data Source      : {result['data_source']}")
    print(f"SQLite Counts    : {result['database']['counts']}")
    print(
        f"Next-Day Forecast: {forecast['predicted_trend']} "
        f"(confidence={forecast['confidence']:.1%}, model={forecast['primary_model']}, "
        f"projected band=${forecast['projected_price_band']['low']}–"
        f"${forecast['projected_price_band']['high']})"
    )
    for model_name, metrics in result["model_metrics"].items():
        print(
            f"  {model_name:20s} -> Accuracy={metrics['accuracy']:.2%}, "
            f"F1-Macro={metrics['f1_macro']:.2%}, Precision={metrics['precision_macro']:.2%}, "
            f"Recall={metrics['recall_macro']:.2%}"
        )
    print("Volatility Regime Findings:")
    for line in result["volatility_analysis"]["findings"]:
        print(f"  - {line}")


if __name__ == "__main__":
    main()
