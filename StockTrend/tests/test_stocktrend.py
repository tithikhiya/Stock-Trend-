"""Unit and integration tests for StockTrend Python backend."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from src.data_collector import generate_calibrated_offline_ohlcv
from src.database import (
    export_powerbi_csvs,
    init_db,
    query_table,
)
from src.modeling import train_and_evaluate_models
from src.pipeline import run_pipeline
from src.preprocessing import classify_trend, compute_technical_indicators
from src.server import create_server


class TestStockTrendBackend(unittest.TestCase):
    """Verify preprocessing, database, ML pipeline, and HTTP endpoints."""

    def test_classify_trend_boundaries(self) -> None:
        self.assertEqual(classify_trend(0.008, 0.005), "UP")
        self.assertEqual(classify_trend(-0.008, 0.005), "DOWN")
        self.assertEqual(classify_trend(0.002, 0.005), "SIDEWAYS")
        self.assertEqual(classify_trend(-0.005, 0.005), "SIDEWAYS")

    def test_indicators_and_modeling(self) -> None:
        raw_df = generate_calibrated_offline_ohlcv("NVDA", years=3)
        enriched = compute_technical_indicators(raw_df, sideways_threshold=0.005)
        for col in ("SMA", "EMA", "RSI", "volatility", "daily_return", "MACD", "BB_Upper", "ATR_14", "OBV", "ADX_14"):
            self.assertIn(col, enriched.columns)

        valid_rsi = enriched["RSI"].dropna()
        self.assertTrue((valid_rsi >= 0).all() and (valid_rsi <= 100).all())

        output = train_and_evaluate_models(enriched, "NVDA")
        self.assertIn("Logistic Regression", output.model_metrics)
        self.assertIn("Random Forest", output.model_metrics)
        self.assertTrue(
            "XGBoost" in output.model_metrics or "Gradient Boosting" in output.model_metrics
        )
        for model_name, metrics in output.model_metrics.items():
            self.assertGreaterEqual(metrics["accuracy"], 0.0)
            self.assertLessEqual(metrics["accuracy"], 1.0)
            self.assertEqual(len(metrics["confusion_matrix"]["matrix"]), 3)
            self.assertIn("Low", output.volatility_analysis["by_model"][model_name])
            self.assertIn("Medium", output.volatility_analysis["by_model"][model_name])
            self.assertIn("High", output.volatility_analysis["by_model"][model_name])

        forecast = output.next_day_forecast
        self.assertIn(forecast["predicted_trend"], ["UP", "DOWN", "SIDEWAYS"])
        self.assertIn("projected_price_band", forecast)
        prob_sum = sum(forecast["probabilities"].values())
        self.assertAlmostEqual(prob_sum, 1.0, places=2)

        self.assertEqual(len(output.multi_horizon_forecast), 4)
        self.assertEqual([h["horizon_days"] for h in output.multi_horizon_forecast], [1, 3, 5, 10])
        self.assertEqual(len(output.forecast_trajectory), 11)
        self.assertGreaterEqual(len(output.signal_drivers), 4)

    def test_end_to_end_pipeline_and_sqlite_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "test.db"
            raw_dir = tmp_dir / "raw"
            pbi_dir = tmp_dir / "powerbi"
            plots_dir = tmp_dir / "plots"

            init_db(db_path)
            result = run_pipeline(
                ticker="NVDA",
                years=2,
                prefer_live=False,
                generate_plots=True,
                db_path=db_path,
                raw_dir=raw_dir,
                powerbi_dir=pbi_dir,
                plots_dir=plots_dir,
            )

            self.assertEqual(result["ticker"], "NVDA")
            self.assertGreater(result["database"]["counts"]["Stock_Prices"], 400)
            self.assertGreater(result["database"]["counts"]["Technical_Indicators"], 400)
            self.assertGreater(result["database"]["counts"]["Prediction_Results"], 100)

            price_rows = query_table("Stock_Prices", ticker="NVDA", limit=5, db_path=db_path)
            self.assertEqual(len(price_rows), 5)
            self.assertIn("close", price_rows[0])

            exported = export_powerbi_csvs("NVDA", db_path=db_path, export_dir=pbi_dir)
            self.assertEqual(len(exported), 4)
            for path_str in exported.values():
                self.assertTrue(Path(path_str).exists())

    def test_http_server_routes(self) -> None:
        server = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("StockTrend Predictor", html)

            csv_text = generate_calibrated_offline_ohlcv("TSLA", years=1).to_csv(index=False)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict-csv",
                data=json.dumps({"csv_text": csv_text, "label": "TEST_TSLA"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                csv_out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(csv_out["ticker"], "TEST_TSLA")
                self.assertIn("XGBoost", csv_out["model_metrics"])

            sc_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict-scenario",
                data=json.dumps({
                    "ticker": "NVDA",
                    "scenario": {"rsi": 28.0, "volatility_pct": 2.2, "daily_return_pct": 1.5},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sc_req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                sc_out = json.loads(resp.read().decode("utf-8"))
                self.assertIn("horizon_1d", sc_out)
                self.assertIn("horizon_5d", sc_out)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
