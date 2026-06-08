import pandas as pd

from src.config.settings import CLEAN_DATA_FILE, RAW_DATA_FILE


def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_FILE)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATA_FILE)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df