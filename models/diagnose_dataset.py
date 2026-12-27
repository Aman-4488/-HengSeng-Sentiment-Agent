
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "model_features.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_models")


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=["Date", "Ticker", "Target_Direction", "Target_Next_Return"]
)

df["Target_Direction"] = df["Target_Direction"].astype(int)

print("\n========== DATASET OVERVIEW ==========")

print("Total records:", len(df))
print("Number of stocks:", df["Ticker"].nunique())
print("Date range:", df["Date"].min(), "to", df["Date"].max())


# --------------------------------------------------
# 2. OVERALL CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== OVERALL CLASS DISTRIBUTION ==========")

print(
    df["Target_Direction"]
    .value_counts()
    .rename(index={0: "DOWN", 1: "UP"})
)

print("\nClass percentages:")

print(
    df["Target_Direction"]
    .value_counts(normalize=True)
    .mul(100)
    .rename(index={0: "DOWN", 1: "UP"})
)


# --------------------------------------------------
# 3. CLASS DISTRIBUTION PER STOCK
# --------------------------------------------------

print("\n========== STOCK-WISE CLASS DISTRIBUTION ==========")

stock_distribution = pd.crosstab(
    df["Ticker"],
    df["Target_Direction"],
    normalize="index"
) * 100

stock_distribution = stock_distribution.rename(
    columns={0: "DOWN %", 1: "UP %"}
)

print(stock_distribution.round(2))


# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# --------------------------------------------------

unique_dates = sorted(df["Date"].unique())

split_index = int(len(unique_dates) * 0.80)

cutoff_date = unique_dates[split_index]

train_df = df[df["Date"] < cutoff_date]
test_df = df[df["Date"] >= cutoff_date]

print("\n========== TRAIN/TEST DISTRIBUTION ==========")

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Cutoff date:", cutoff_date)

print("\nTraining class distribution:")

print(
    train_df["Target_Direction"]
    .value_counts(normalize=True)
    .mul(100)
)

print("\nTesting class distribution:")

print(
    test_df["Target_Direction"]
    .value_counts(normalize=True)
    .mul(100)
)


# --------------------------------------------------
# 5. MAJORITY CLASS BASELINE
# --------------------------------------------------

majority_class = train_df["Target_Direction"].mode()[0]

baseline_predictions = np.full(
    len(test_df),
    majority_class
)

baseline_accuracy = accuracy_score(
    test_df["Target_Direction"],
    baseline_predictions
)

print("\n========== BASELINE PERFORMANCE ==========")

print("Majority training class:", majority_class)
print("Baseline test accuracy:", round(baseline_accuracy, 4))


# --------------------------------------------------
# 6. TEST EXISTING CLASSIFIERS
# --------------------------------------------------

categorical_columns = [
    col for col in ["Ticker", "Exchange"]
    if col in df.columns
]

X = df.drop(
    columns=[
        "Date",
        "Target_Next_Return",
        "Target_Direction"
    ],
    errors="ignore"
)

X = pd.get_dummies(
    X,
    columns=categorical_columns,
    dtype=int
)

X = X.select_dtypes(include=[np.number])

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

X_train = X.loc[train_df.index]
X_test = X.loc[test_df.index]

y_test = test_df["Target_Direction"]

print("\n========== EXISTING MODEL PERFORMANCE ==========")

for model_name in [
    "random_forest_classifier.pkl",
    "xgboost_classifier.pkl"
]:

    model_path = os.path.join(MODEL_DIR, model_name)

    if not os.path.exists(model_path):
        print(f"\nModel not found: {model_name}")
        continue

    saved_data = joblib.load(model_path)

    model = saved_data["model"]

    expected_features = saved_data["features"]

    X_test_aligned = X_test.reindex(
        columns=expected_features,
        fill_value=0
    )

    predictions = model.predict(X_test_aligned)

    print(f"\nModel: {model_name}")

    print(
        "Prediction distribution:",
        pd.Series(predictions).value_counts().to_dict()
    )

    print(
        "Accuracy:",
        round(accuracy_score(y_test, predictions), 4)
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["DOWN", "UP"],
            zero_division=0
        )
    )


# --------------------------------------------------
# 7. RETURN DISTRIBUTION
# --------------------------------------------------

print("\n========== NEXT-DAY RETURN STATISTICS ==========")

print(df["Target_Next_Return"].describe())

print("\n========== DIAGNOSTICS COMPLETED ==========")
