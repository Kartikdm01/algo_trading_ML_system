from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTIONS_DIR = DATA_DIR / "predictions"

MODEL_DIR = BASE_DIR / "models"
SAVED_MODEL_DIR = MODEL_DIR / "saved_models"
REPORTS_DIR = MODEL_DIR / "reports"

CANDLE_INTERVAL = "15m"
DATA_PERIOD = "60d"

RAW_DATA_FILE = RAW_DATA_DIR / "nifty50_15min_raw.csv"
CLEAN_DATA_FILE = PROCESSED_DATA_DIR / "nifty50_15min_clean.csv"