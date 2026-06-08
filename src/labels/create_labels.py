import numpy as np
import pandas as pd

from src.config.settings import PROCESSED_DATA_DIR


FEATURE_DATA_FILE = PROCESSED_DATA_DIR / "nifty50_15min_features.csv"
LABELED_DATA_FILE = PROCESSED_DATA_DIR / "nifty50_15min_labeled.csv"


LOOKAHEAD_CANDLES = 4

TARGET_PCT = 0.012
STOP_LOSS_PCT = 0.006


def label_trade_quality(stock_df: pd.DataFrame) -> pd.DataFrame:
    stock_df = stock_df.copy()
    stock_df = stock_df.sort_values("datetime").reset_index(drop=True)

    labels = []
    exit_reasons = []
    max_future_returns = []
    min_future_returns = []

    for i in range(len(stock_df)):
        entry_price = stock_df.loc[i, "close"]

        target_price = entry_price * (1 + TARGET_PCT)
        stop_price = entry_price * (1 - STOP_LOSS_PCT)

        future_data = stock_df.iloc[i + 1: i + 1 + LOOKAHEAD_CANDLES]

        label = 0
        exit_reason = "no_target"

        if future_data.empty:
            labels.append(np.nan)
            exit_reasons.append("no_future_data")
            max_future_returns.append(np.nan)
            min_future_returns.append(np.nan)
            continue

        max_return = (future_data["high"].max() - entry_price) / entry_price
        min_return = (future_data["low"].min() - entry_price) / entry_price

        for _, row in future_data.iterrows():
            hit_target = row["high"] >= target_price
            hit_stop = row["low"] <= stop_price

            if hit_stop and hit_target:
                label = 0
                exit_reason = "both_hit_same_candle_assume_stop"
                break

            if hit_stop:
                label = 0
                exit_reason = "stop_loss_hit"
                break

            if hit_target:
                label = 1
                exit_reason = "target_hit"
                break

        labels.append(label)
        exit_reasons.append(exit_reason)
        max_future_returns.append(max_return)
        min_future_returns.append(min_return)

    stock_df["label"] = labels
    stock_df["exit_reason"] = exit_reasons
    stock_df["max_future_return"] = max_future_returns
    stock_df["min_future_return"] = min_future_returns

    return stock_df


def create_labels() -> pd.DataFrame:
    df = pd.read_csv(FEATURE_DATA_FILE)
    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.groupby("symbol", group_keys=False).apply(label_trade_quality)

    df = df.dropna(subset=["label"])

    df["label"] = df["label"].astype(int)

    df.to_csv(LABELED_DATA_FILE, index=False)

    print(f"Labeled data saved to: {LABELED_DATA_FILE}")

    print("\nLabel Distribution:")
    print(df["label"].value_counts(normalize=True))

    print("\nExit Reason Distribution:")
    print(df["exit_reason"].value_counts(normalize=True))

    return df


if __name__ == "__main__":
    create_labels()