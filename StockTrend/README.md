# StockTrend: Financial Market Trend Analysis and Prediction Using Historical Stock Data

**SDG Alignment:** SDG 8 – Decent Work and Economic Growth  
**Case Study Focus:** NVIDIA Corporation (`NASDAQ: NVDA`) — with support for additional equities (`AAPL`, `MSFT`, `GOOGL`, `AMD`)

---

## 1. Project Overview & Research Contribution

Ordinary retail investors and learners often struggle to interpret large volumes of historical OHLCV data, calculate technical indicators manually, and evaluate whether predictive models remain reliable during turbulent market periods.

**Research Question Investigated:**
> *How does market volatility affect the accuracy of machine-learning-based short-term stock trend prediction using historical price and technical indicators?*

Rather than presenting predictions as guaranteed financial advice, StockTrend:
1. Automates historical data collection, cleaning, and technical indicator calculation (`SMA`, `EMA`, `RSI`, daily percentage returns, rolling volatility).
2. Stores processed datasets in SQLite (`Stock_Prices`, `Technical_Indicators`, `Prediction_Results`).
3. Trains and compares **Logistic Regression** and **Random Forest** classifiers using a strict chronological 80/20 split (no lookahead leakage) to classify next-trading-day direction into **UP**, **DOWN**, or **SIDEWAYS**.
4. Evaluates models across **Accuracy, Precision, Recall, F1-score, and 3x3 Confusion Matrices**, and slices holdout performance across **Low, Medium, and High** volatility regimes.
5. Serves an interactive Python-backed web dashboard and exports **Power BI-ready CSV datasets**.

> **Important Limitation & Uncertainty Disclaimer:**  
> Historical price-based models cannot reliably predict unexpected news, earnings surprises, geopolitical events, or sudden market shocks. StockTrend explicitly reports class probabilities, volatility regimes, and uncertainty notices rather than investment advice.

---

## 2. Architecture & Project Structure

```text
StockTrend/
├── data/
│   ├── raw/                  # Cached CSVs downloaded from Yahoo Finance
│   └── stocktrend.db         # SQLite database (3 core tables + metadata)
├── exports/
│   ├── plots/                # Matplotlib EDA charts (PNG)
│   └── powerbi/              # Power BI-ready CSV exports
├── frontend/
│   ├── index.html            # Interactive StockTrend Dashboard
│   ├── styles.css            # Dark-mode financial analytics UI
│   └── app.js                # Custom Canvas charts & REST API client
├── src/
│   ├── config.py             # Paths, windows, and default thresholds
│   ├── data_collector.py     # yfinance / Yahoo v8 API + offline fallback
│   ├── preprocessing.py      # Data cleaning, SMA, EMA, RSI, volatility, targets
│   ├── database.py           # SQLite persistence & Power BI CSV export
│   ├── eda.py                # Exploratory statistics & matplotlib EDA plots
│   ├── modeling.py           # Logistic Regression, Random Forest & regime study
│   ├── pipeline.py           # End-to-end orchestrator & CLI
│   └── server.py             # Python ThreadingHTTPServer REST API & static host
├── tests/
│   └── test_stocktrend.py    # Unit & integration test suite
└── requirements.txt
```

---

## 3. SQLite Database Schema

- **`Stock_Prices`**: `Date`, `ticker`, `open`, `high`, `low`, `close`, `volume`
- **`Technical_Indicators`**: `Date`, `ticker`, `SMA`, `EMA`, `RSI`, `volatility`, `daily_return`, `sma_50`
- **`Prediction_Results`**: `Date`, `ticker`, `predicted_trend`, `actual_trend`, `model`, `confidence`, `prob_down`, `prob_sideways`, `prob_up`, `volatility`, `volatility_regime`, `actual_return`

---

## 4. How to Run

### Run the Backend Pipeline (CLI)
```powershell
cd C:\Users\tithi\.gemini\antigravity\scratch\StockTrend
python -m src.pipeline --ticker NVDA
```
*(Optional: install `yfinance` via `pip install -r requirements.txt` to use the `yfinance` library directly; the collector also supports Yahoo Finance's HTTP v8 API and includes a calibrated offline fallback when air-gapped.)*

### One-Step Launch (Runs Tests + Starts Server + Opens Browser)
```powershell
cd C:\Users\tithi\.gemini\antigravity\scratch\StockTrend
python app.py
```
This automatically executes the full test suite, starts the Python backend server (port `8000` or next available port), and opens the StockTrend dashboard in your browser.

### Start the Python Web Server Directly (Skip Tests)
```powershell
python app.py --skip-tests
```

### Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 5. Power BI Integration

Click **Export Power BI CSVs** in the dashboard (or run the pipeline CLI) to generate:
- `exports/powerbi/Stock_Prices_<TICKER>.csv`
- `exports/powerbi/Technical_Indicators_<TICKER>.csv`
- `exports/powerbi/Prediction_Results_<TICKER>.csv`
- `exports/powerbi/PowerBI_StockTrend_Joined_<TICKER>.csv`

In **Power BI Desktop**, choose **Get Data → Text/CSV** and import `PowerBI_StockTrend_Joined_NVDA.csv` (or connect directly to `data/stocktrend.db` via an SQLite ODBC driver).
