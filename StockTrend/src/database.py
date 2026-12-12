"""SQLite persistence layer for StockTrend.

Implements the three core tables specified in the architecture:
- Stock_Prices(Date, ticker, open, high, low, close, volume)
- Technical_Indicators(Date, ticker, SMA, EMA, RSI, volatility, daily_return, sma_50)
- Prediction_Results(Date, ticker, predicted_trend, actual_trend, model, ...)
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import DB_PATH, POWERBI_DIR


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory enabled and close on exit."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize required SQLite tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS Stock_Prices (
                Date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                PRIMARY KEY (Date, ticker)
            );

            CREATE TABLE IF NOT EXISTS Technical_Indicators (
                Date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                SMA REAL,
                EMA REAL,
                RSI REAL,
                volatility REAL,
                daily_return REAL,
                sma_50 REAL,
                PRIMARY KEY (Date, ticker)
            );

            CREATE TABLE IF NOT EXISTS Prediction_Results (
                Date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                predicted_trend TEXT NOT NULL,
                actual_trend TEXT NOT NULL,
                model TEXT NOT NULL,
                confidence REAL,
                prob_down REAL,
                prob_sideways REAL,
                prob_up REAL,
                volatility REAL,
                volatility_regime TEXT,
                actual_return REAL,
                PRIMARY KEY (Date, ticker, model)
            );

            CREATE TABLE IF NOT EXISTS Pipeline_Metadata (
                ticker TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_prices_ticker_date
                ON Stock_Prices (ticker, Date);
            CREATE INDEX IF NOT EXISTS idx_indicators_ticker_date
                ON Technical_Indicators (ticker, Date);
            CREATE INDEX IF NOT EXISTS idx_predictions_ticker_model_date
                ON Prediction_Results (ticker, model, Date);
            """
        )
        conn.commit()


def save_stock_prices(
    df: pd.DataFrame, ticker: str, db_path: Path = DB_PATH
) -> int:
    """Replace Stock_Prices rows for a ticker and return inserted row count."""
    init_db(db_path)
    records = [
        (
            str(row.Date),
            ticker.upper(),
            float(row.open),
            float(row.high),
            float(row.low),
            float(row.close),
            int(row.volume),
        )
        for row in df.itertuples(index=False)
    ]
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM Stock_Prices WHERE ticker = ?", (ticker.upper(),))
        conn.executemany(
            """
            INSERT INTO Stock_Prices (Date, ticker, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return len(records)


def save_technical_indicators(
    df: pd.DataFrame, ticker: str, db_path: Path = DB_PATH
) -> int:
    """Replace Technical_Indicators rows for a ticker and return inserted count."""
    init_db(db_path)
    records = [
        (
            str(row.Date),
            ticker.upper(),
            None if pd.isna(row.SMA) else float(row.SMA),
            None if pd.isna(row.EMA) else float(row.EMA),
            None if pd.isna(row.RSI) else float(row.RSI),
            None if pd.isna(row.volatility) else float(row.volatility),
            None if pd.isna(row.daily_return) else float(row.daily_return),
            None if pd.isna(row.sma_50) else float(row.sma_50),
        )
        for row in df.itertuples(index=False)
    ]
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM Technical_Indicators WHERE ticker = ?", (ticker.upper(),)
        )
        conn.executemany(
            """
            INSERT INTO Technical_Indicators (
                Date, ticker, SMA, EMA, RSI, volatility, daily_return, sma_50
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return len(records)


def save_prediction_results(
    df: pd.DataFrame, ticker: str, db_path: Path = DB_PATH
) -> int:
    """Replace Prediction_Results rows for a ticker and return inserted count."""
    init_db(db_path)
    records = [
        (
            str(row.Date),
            ticker.upper(),
            str(row.predicted_trend),
            str(row.actual_trend),
            str(row.model),
            None if pd.isna(row.confidence) else float(row.confidence),
            None if pd.isna(row.prob_down) else float(row.prob_down),
            None if pd.isna(row.prob_sideways) else float(row.prob_sideways),
            None if pd.isna(row.prob_up) else float(row.prob_up),
            None if pd.isna(row.volatility) else float(row.volatility),
            str(row.volatility_regime),
            None if pd.isna(row.actual_return) else float(row.actual_return),
        )
        for row in df.itertuples(index=False)
    ]
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM Prediction_Results WHERE ticker = ?", (ticker.upper(),)
        )
        conn.executemany(
            """
            INSERT INTO Prediction_Results (
                Date, ticker, predicted_trend, actual_trend, model,
                confidence, prob_down, prob_sideways, prob_up,
                volatility, volatility_regime, actual_return
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return len(records)


def save_pipeline_metadata(
    ticker: str, payload: dict[str, Any], updated_at: str, db_path: Path = DB_PATH
) -> None:
    """Persist computed analytics, metrics, and forecast summary as JSON."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO Pipeline_Metadata (ticker, payload_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
            """,
            (ticker.upper(), json.dumps(payload), updated_at),
        )
        conn.commit()


def load_pipeline_metadata(
    ticker: str, db_path: Path = DB_PATH
) -> dict[str, Any] | None:
    """Load persisted pipeline analytics metadata for a ticker."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM Pipeline_Metadata WHERE ticker = ?",
            (ticker.upper(),),
        ).fetchone()
    if row is None:
        return None
    return json.loads(row["payload_json"])


def query_table(
    table_name: str,
    ticker: str | None = None,
    limit: int = 200,
    descending: bool = True,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Query rows from one of the three allowed core SQLite tables."""
    allowed = {"Stock_Prices", "Technical_Indicators", "Prediction_Results"}
    if table_name not in allowed:
        raise ValueError(f"Unsupported table: {table_name}")

    init_db(db_path)
    order = "DESC" if descending else "ASC"
    params: list[Any] = []
    where_clause = ""
    if ticker:
        where_clause = "WHERE ticker = ?"
        params.append(ticker.upper())
    params.append(int(limit))

    sql = f"SELECT * FROM {table_name} {where_clause} ORDER BY Date {order} LIMIT ?"
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def export_powerbi_csvs(
    ticker: str | None = None,
    db_path: Path = DB_PATH,
    export_dir: Path = POWERBI_DIR,
) -> dict[str, str]:
    """Export SQLite tables and a joined analytical view as Power BI-ready CSVs."""
    init_db(db_path)
    export_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{ticker.upper()}" if ticker else ""

    tables = ["Stock_Prices", "Technical_Indicators", "Prediction_Results"]
    exported: dict[str, str] = {}

    with get_connection(db_path) as conn:
        for table in tables:
            if ticker:
                df = pd.read_sql_query(
                    f"SELECT * FROM {table} WHERE ticker = ? ORDER BY Date ASC",
                    conn,
                    params=(ticker.upper(),),
                )
            else:
                df = pd.read_sql_query(
                    f"SELECT * FROM {table} ORDER BY ticker, Date ASC", conn
                )
            out_path = export_dir / f"{table}{suffix}.csv"
            df.to_csv(out_path, index=False)
            exported[table] = str(out_path)

        # Joined analytical view specifically tailored for Power BI dashboards
        join_sql = """
            SELECT
                p.Date,
                p.ticker,
                p.open,
                p.high,
                p.low,
                p.close,
                p.volume,
                t.SMA,
                t.EMA,
                t.RSI,
                t.volatility,
                t.daily_return,
                t.sma_50,
                r.model,
                r.predicted_trend,
                r.actual_trend,
                CASE WHEN r.predicted_trend = r.actual_trend THEN 1 ELSE 0 END AS is_correct,
                r.confidence,
                r.volatility_regime,
                r.actual_return
            FROM Stock_Prices p
            LEFT JOIN Technical_Indicators t
                ON p.Date = t.Date AND p.ticker = t.ticker
            LEFT JOIN Prediction_Results r
                ON p.Date = r.Date AND p.ticker = r.ticker
        """
        if ticker:
            join_df = pd.read_sql_query(
                join_sql + " WHERE p.ticker = ? ORDER BY p.Date ASC",
                conn,
                params=(ticker.upper(),),
            )
        else:
            join_df = pd.read_sql_query(
                join_sql + " ORDER BY p.ticker, p.Date ASC", conn
            )
        joined_path = export_dir / f"PowerBI_StockTrend_Joined{suffix}.csv"
        join_df.to_csv(joined_path, index=False)
        exported["PowerBI_StockTrend_Joined"] = str(joined_path)

    return exported
