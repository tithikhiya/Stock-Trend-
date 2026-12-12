"""Python HTTP backend server for StockTrend REST API and dashboard UI."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.config import (
    DB_PATH,
    DEFAULT_TICKER,
    FRONTEND_DIR,
    SIDEWAYS_THRESHOLD,
    SUPPORTED_TICKERS,
)
from src.database import export_powerbi_csvs, init_db
from src.pipeline import (
    get_or_run_dashboard_data,
    get_table_preview,
    predict_from_csv_text,
    run_pipeline,
    run_scenario_prediction,
)


class _SingleBindHTTPServer(ThreadingHTTPServer):
    """Prevent Windows SO_REUSEADDR from allowing duplicate binds on the same port."""

    allow_reuse_address = False


class StockTrendHandler(BaseHTTPRequestHandler):
    """REST API and static asset handler for the StockTrend web application."""

    server_version = "StockTrendPythonBackend/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        """Emit concise server request logs."""
        print(f"[StockTrend] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path, content_type: str) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
            return
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:  # noqa: N802
        """Handle GET requests for static frontend and REST API routes."""
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._send_file(FRONTEND_DIR / "index.html", "text/html; charset=utf-8")
                return
            if path == "/styles.css":
                self._send_file(FRONTEND_DIR / "styles.css", "text/css; charset=utf-8")
                return
            if path == "/app.js":
                self._send_file(
                    FRONTEND_DIR / "app.js", "application/javascript; charset=utf-8"
                )
                return

            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "service": "StockTrend Python Backend"},
                )
                return

            if path == "/api/tickers":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "default": DEFAULT_TICKER,
                        "supported": [
                            {"ticker": k, "name": v}
                            for k, v in SUPPORTED_TICKERS.items()
                        ],
                    },
                )
                return

            if path == "/api/dashboard":
                ticker = params.get("ticker", [DEFAULT_TICKER])[0].strip().upper()
                data = get_or_run_dashboard_data(ticker=ticker, db_path=DB_PATH)
                self._send_json(HTTPStatus.OK, data)
                return

            if path == "/api/tables":
                table = params.get("table", ["Stock_Prices"])[0]
                ticker = params.get("ticker", [DEFAULT_TICKER])[0].strip().upper()
                limit = min(int(params.get("limit", ["50"])[0]), 500)
                rows = get_table_preview(
                    table_name=table, ticker=ticker, limit=limit, db_path=DB_PATH
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"table": table, "ticker": ticker, "count": len(rows), "rows": rows},
                )
                return

            if path == "/api/export/powerbi":
                ticker = params.get("ticker", [DEFAULT_TICKER])[0].strip().upper()
                exported = export_powerbi_csvs(ticker=ticker, db_path=DB_PATH)
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "exported", "ticker": ticker, "files": exported},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"}
            )

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST requests for pipeline, CSV prediction, or What-If scenarios."""
        parsed = urlparse(self.path)
        if parsed.path not in {
            "/api/run-pipeline",
            "/api/predict-csv",
            "/api/predict-scenario",
        }:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown POST route"})
            return

        try:
            body = self._read_json_body()
            threshold = float(body.get("sideways_threshold", SIDEWAYS_THRESHOLD))
            if not (0.001 <= threshold <= 0.05):
                raise ValueError("sideways_threshold must be between 0.001 and 0.05.")

            if parsed.path == "/api/predict-csv":
                csv_text = str(body.get("csv_text", ""))
                label = str(body.get("label", "CUSTOM_CSV"))
                data = predict_from_csv_text(
                    csv_text=csv_text,
                    label=label,
                    sideways_threshold=threshold,
                    db_path=DB_PATH,
                )
                self._send_json(HTTPStatus.OK, data)
                return

            ticker = str(body.get("ticker", DEFAULT_TICKER)).strip().upper()
            if not ticker or len(ticker) > 16:
                raise ValueError("Invalid ticker symbol.")

            if parsed.path == "/api/predict-scenario":
                scenario = body.get("scenario", {})
                if not isinstance(scenario, dict):
                    raise ValueError("scenario must be an object of numeric fields.")
                numeric_scenario = {k: float(v) for k, v in scenario.items()}
                result = run_scenario_prediction(
                    ticker=ticker,
                    scenario=numeric_scenario,
                    sideways_threshold=threshold,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            prefer_live = bool(body.get("prefer_live", True))
            data = run_pipeline(
                ticker=ticker,
                sideways_threshold=threshold,
                prefer_live=prefer_live,
                db_path=DB_PATH,
            )
            self._send_json(HTTPStatus.OK, data)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Pipeline failed: {exc}"}
            )


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Initialize SQLite schema and return a configured ThreadingHTTPServer."""
    init_db(DB_PATH)
    return _SingleBindHTTPServer((host, port), StockTrendHandler)


def main() -> None:
    """Start the StockTrend Python backend server."""
    parser = argparse.ArgumentParser(description="Start the StockTrend web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=8000, help="TCP port")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"StockTrend Python backend running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down StockTrend server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
