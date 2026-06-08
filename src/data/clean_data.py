import pandas as pd

from src.config.settings import CLEAN_DATA_FILE, PROCESSED_DATA_DIR, RAW_DATA_FILE


def clean_market_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_FILE)

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    numeric_cols = ["open", "high", "low", "close", "volume"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["datetime", "symbol"] + numeric_cols)

    df = df.drop_duplicates(subset=["datetime", "symbol"])
    df = df.sort_values(["symbol", "datetime"])

    df = df[df["volume"] > 0]

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(CLEAN_DATA_FILE, index=False)

    print(f"Clean data saved to: {CLEAN_DATA_FILE}")

    return df


if __name__ == "__main__":
    clean_market_data()