import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

from src.config.settings import PROCESSED_DATA_DIR, SAVED_MODEL_DIR, REPORTS_DIR


LABELED_DATA_FILE = PROCESSED_DATA_DIR / "nifty50_15min_labeled.csv"
MODEL_FILE = SAVED_MODEL_DIR / "xgboost_model1_opportunity_filter.pkl"
REPORT_FILE = REPORTS_DIR / "model1_training_report.txt"

FEATURE_COLUMNS = [
    "return_1",
    "return_3",
    "return_5",
    "ema_gap",
    "rsi",
    "atr_pct",
    "range_pct",
    "volume_ratio",
    "adx",
]

THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70]

MIN_TRADES_FOR_MODEL2 = 100
MAX_TRADES_FOR_MODEL2 = 300


def apply_candidate_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df[
        (df["adx"] > 12)
        & (df["volume_ratio"] > 1.0)
        & (df["atr_pct"] > 0.0008)
        & (df["atr_pct"] < 0.04)
        & (df["rsi"] > 40)
        & (df["rsi"] < 85)
    ]

    return df


def calculate_trade_score(predicted_trades: int) -> float:
    if predicted_trades < MIN_TRADES_FOR_MODEL2:
        return predicted_trades / MIN_TRADES_FOR_MODEL2

    if predicted_trades > MAX_TRADES_FOR_MODEL2:
        return MAX_TRADES_FOR_MODEL2 / predicted_trades

    return 1.0


def train_model1():
    df = pd.read_csv(LABELED_DATA_FILE)
    df["datetime"] = pd.to_datetime(df["datetime"])

    df = df.dropna(subset=FEATURE_COLUMNS + ["label"])
    df = df.sort_values("datetime")

    print("Before candidate filter:", len(df))
    print(df["label"].value_counts(normalize=True))

    df = apply_candidate_filter(df)

    print("\nAfter candidate filter:", len(df))
    print(df["label"].value_counts(normalize=True))

    X = df[FEATURE_COLUMNS]
    y = df["label"]

    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    if positive_count == 0:
        raise ValueError("No positive labels found after filtering.")

    scale_pos_weight = negative_count / positive_count

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Negative labels:", negative_count)
    print("Positive labels:", positive_count)
    print("Scale pos weight:", scale_pos_weight)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=5,
        gamma=1,
        reg_alpha=0.5,
        reg_lambda=2,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]

    report_lines = []
    report_lines.append("MODEL 1: XGBoost Opportunity Filter\n\n")
    report_lines.append(f"Scale Pos Weight: {scale_pos_weight}\n")
    report_lines.append(f"Min Trades For Model 2: {MIN_TRADES_FOR_MODEL2}\n")
    report_lines.append(f"Max Trades For Model 2: {MAX_TRADES_FOR_MODEL2}\n")
    report_lines.append("\nThreshold Testing:\n")

    best_threshold = None
    best_score = -1

    for threshold in THRESHOLDS:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        predicted_trades = int(y_pred.sum())
        trade_score = calculate_trade_score(predicted_trades)

        custom_score = (
            precision * 0.40
            + recall * 0.30
            + f1 * 0.20
            + trade_score * 0.10
        )

        line = (
            f"Threshold: {threshold} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f} | "
            f"Predicted Trades: {predicted_trades} | "
            f"Trade Score: {trade_score:.4f} | "
            f"Custom Score: {custom_score:.4f}"
        )

        print(line)
        report_lines.append(line + "\n")

        if custom_score > best_score:
            best_score = custom_score
            best_threshold = threshold

    final_pred = (y_proba >= best_threshold).astype(int)
    final_report = classification_report(y_test, final_pred, zero_division=0)

    print("\nBest Threshold:", best_threshold)
    print("Best Custom Score:", best_score)
    print(final_report)

    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    with open(REPORT_FILE, "w") as f:
        f.writelines(report_lines)
        f.write("\nBest Threshold:\n")
        f.write(str(best_threshold))
        f.write("\n\nBest Custom Score:\n")
        f.write(str(best_score))
        f.write("\n\nFinal Classification Report:\n")
        f.write(final_report)
        f.write("\n\nFeature Columns:\n")

        for col in FEATURE_COLUMNS:
            f.write(f"- {col}\n")

    print(f"\nModel saved to: {MODEL_FILE}")
    print(f"Report saved to: {REPORT_FILE}")

    return model


if __name__ == "__main__":
    train_model1()