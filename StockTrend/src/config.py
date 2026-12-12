"""Configuration constants for the StockTrend analytics and prediction system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "stocktrend.db"
EXPORTS_DIR = BASE_DIR / "exports"
POWERBI_DIR = EXPORTS_DIR / "powerbi"
PLOTS_DIR = EXPORTS_DIR / "plots"
FRONTEND_DIR = BASE_DIR / "frontend"

DEFAULT_TICKER = "NVDA"
DEFAULT_YEARS = 5
SMA_WINDOW = 20
SMA_LONG_WINDOW = 50
EMA_WINDOW = 20
RSI_WINDOW = 14
VOLATILITY_WINDOW = 20

# Next-day return threshold separating SIDEWAYS from UP/DOWN (0.5% = 0.005)
SIDEWAYS_THRESHOLD = 0.005
TRAIN_SPLIT_RATIO = 0.80

TREND_LABELS = ["DOWN", "SIDEWAYS", "UP"]
REGIME_LABELS = ["Low", "Medium", "High"]

SUPPORTED_TICKERS = {
    "NVDA": "NVIDIA Corporation (NASDAQ: NVDA)",
    "AAPL": "Apple Inc. (NASDAQ: AAPL)",
    "MSFT": "Microsoft Corporation (NASDAQ: MSFT)",
    "GOOGL": "Alphabet Inc. (NASDAQ: GOOGL)",
    "AMD": "Advanced Micro Devices, Inc. (NASDAQ: AMD)",
}
