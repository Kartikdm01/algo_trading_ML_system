import pandas as pd
import yfinance as yf

from src.config.settings import (
    RAW_DATA_DIR,
    RAW_DATA_FILE,
    CANDLE_INTERVAL,
    DATA_PERIOD,
)

from src.config.universe import NIFTY_50_SYMBOLS


def fetch_single_stock(symbol: str) -> pd.DataFrame:
    print(f"Fetching {symbol}...")

    df = yf.download(
        tickers=symbol,
        period=DATA_PERIOD,
        interval=CANDLE_INTERVAL,
        progress=False,
        auto_adjust=False,
    )

    if df.empty:
        print(f"No data found for {symbol}")
        return pd.DataFrame()

    # Flatten MultiIndex columns if they exist
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    df["symbol"] = symbol

    df = df.rename(
        columns={
            "Datetime": "datetime",
            "Date": "datetime",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    required_cols = [
        "datetime",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    df = df[required_cols]

    return df


def fetch_all_stocks() -> pd.DataFrame:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_data = []

    for symbol in NIFTY_50_SYMBOLS:
        stock_data = fetch_single_stock(symbol)

        if not stock_data.empty:
            all_data.append(stock_data)

    if not all_data:
        raise ValueError("No stock data fetched.")

    final_df = pd.concat(all_data, ignore_index=True)

    final_df.to_csv(RAW_DATA_FILE, index=False)

    print(f"Raw data saved to: {RAW_DATA_FILE}")

    return final_df


if __name__ == "__main__":
    fetch_all_stocks()