import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, ADXIndicator
from ta.volatility import AverageTrueRange

from src.config.settings import CLEAN_DATA_FILE, PROCESSED_DATA_DIR


FEATURE_DATA_FILE = PROCESSED_DATA_DIR / "nifty50_15min_features.csv"


def add_features(stock_df: pd.DataFrame) -> pd.DataFrame:
    stock_df = stock_df.copy()
    stock_df = stock_df.sort_values("datetime")

    stock_df["return_1"] = stock_df["close"].pct_change(1)
    stock_df["return_3"] = stock_df["close"].pct_change(3)
    stock_df["return_5"] = stock_df["close"].pct_change(5)

    stock_df["ema_9"] = EMAIndicator(
        close=stock_df["close"],
        window=9
    ).ema_indicator()

    stock_df["ema_20"] = EMAIndicator(
        close=stock_df["close"],
        window=20
    ).ema_indicator()

    stock_df["ema_gap"] = (stock_df["ema_9"] - stock_df["ema_20"]) / stock_df["close"]

    stock_df["rsi"] = RSIIndicator(
        close=stock_df["close"],
        window=14
    ).rsi()

    atr = AverageTrueRange(
        high=stock_df["high"],
        low=stock_df["low"],
        close=stock_df["close"],
        window=14
    )

    stock_df["atr"] = atr.average_true_range()
    stock_df["atr_pct"] = stock_df["atr"] / stock_df["close"]

    stock_df["range_pct"] = (stock_df["high"] - stock_df["low"]) / stock_df["close"]

    stock_df["volume_avg_20"] = stock_df["volume"].rolling(window=20).mean()
    stock_df["volume_ratio"] = stock_df["volume"] / stock_df["volume_avg_20"]

    adx = ADXIndicator(
        high=stock_df["high"],
        low=stock_df["low"],
        close=stock_df["close"],
        window=14
    )

    stock_df["adx"] = adx.adx()

    return stock_df


def build_features() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATA_FILE)
    df["datetime"] = pd.to_datetime(df["datetime"])

    df = (
        df.groupby("symbol", group_keys=False)[df.columns]
        .apply(add_features)
    )

    df = df.dropna()

    df.to_csv(FEATURE_DATA_FILE, index=False)

    print(f"Feature data saved to: {FEATURE_DATA_FILE}")

    return df


if __name__ == "__main__":
    build_features()