import os
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBClassifier, XGBRegressor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "model_features.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_models")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "predictions")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

EXCLUDED_COLUMNS = [
    "Date",
    "Target_Next_Return",
    "Target_Direction"
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset():

    logging.info("Loading feature dataset...")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    required = [
        "Date",
        "Ticker",
        "Target_Next_Return",
        "Target_Direction"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(
        subset=[
            "Date",
            "Ticker",
            "Target_Next_Return",
            "Target_Direction"
        ]
    ).copy()

    df["Target_Direction"] = df[
        "Target_Direction"
    ].astype(int)

    df = df.sort_values(
        ["Date", "Ticker"]
    ).reset_index(drop=True)

    logging.info(f"Dataset shape: {df.shape}")
    logging.info(
        f"Unique stocks: {df['Ticker'].nunique()}"
    )

    return df


# --------------------------------------------------
# CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

def chronological_split(df):

    unique_dates = np.sort(
        df["Date"].unique()
    )

    if len(unique_dates) < 5:
        raise ValueError("Insufficient dates for training.")

    split_index = int(len(unique_dates) * 0.80)

    split_index = max(
        1,
        min(split_index, len(unique_dates) - 1)
    )

    cutoff_date = unique_dates[split_index]

    train_df = df[
        df["Date"] < cutoff_date
    ].copy()

    test_df = df[
        df["Date"] >= cutoff_date
    ].copy()

    logging.info(f"Training cutoff: {cutoff_date}")
    logging.info(f"Training records: {len(train_df)}")
    logging.info(f"Testing records: {len(test_df)}")

    return train_df, test_df


# --------------------------------------------------
# FEATURE PREPARATION
# --------------------------------------------------

def prepare_features(train_df, test_df):

    categorical_columns = [
        col for col in ["Ticker", "Exchange"]
        if col in train_df.columns
    ]

    X_train = train_df.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore"
    ).copy()

    X_test = test_df.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore"
    ).copy()

    X_train = pd.get_dummies(
        X_train,
        columns=categorical_columns,
        dtype=int
    )

    X_test = pd.get_dummies(
        X_test,
        columns=categorical_columns,
        dtype=int
    )

    # Use training feature structure for testing
    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    X_train = X_train.select_dtypes(
        include=[np.number]
    )

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    X_train = X_train.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    X_test = X_test.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return X_train, X_test


# --------------------------------------------------
# CLASSIFICATION TRAINING
# --------------------------------------------------

def train_classification_models(
    X_train,
    X_test,
    y_train,
    y_test
):

    models = {

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }

    results = {}
    confusion_reports = []

    # Majority-class baseline
    baseline_class = y_train.mode()[0]

    baseline_predictions = np.full(
        len(y_test),
        baseline_class
    )

    results["Majority Baseline"] = {
        "Accuracy": accuracy_score(
            y_test, baseline_predictions
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test, baseline_predictions
        ),
        "Precision": precision_score(
            y_test, baseline_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, baseline_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, baseline_predictions, zero_division=0
        )
    }

    confusion_reports.append({
        "Model": "Majority Baseline",
        "TN": confusion_matrix(
            y_test, baseline_predictions, labels=[0, 1]
        )[0, 0],
        "FP": confusion_matrix(
            y_test, baseline_predictions, labels=[0, 1]
        )[0, 1],
        "FN": confusion_matrix(
            y_test, baseline_predictions, labels=[0, 1]
        )[1, 0],
        "TP": confusion_matrix(
            y_test, baseline_predictions, labels=[0, 1]
        )[1, 1]
    })

    for name, model in models.items():

        logging.info(f"Training {name} classifier...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[name] = {
            "Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        confusion_reports.append({
            "Model": name,
            "TN": matrix[0, 0],
            "FP": matrix[0, 1],
            "FN": matrix[1, 0],
            "TP": matrix[1, 1]
        })

        filename = (
            name.lower().replace(" ", "_")
            + "_classifier.pkl"
        )

        joblib.dump(
            {
                "model": model,
                "features": list(X_train.columns)
            },
            os.path.join(MODEL_DIR, filename)
        )

        logging.info(f"{name} classifier saved.")

    confusion_df = pd.DataFrame(
        confusion_reports
    )

    confusion_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "classification_confusion_matrix.csv"
        ),
        index=False
    )

    return results


# --------------------------------------------------
# REGRESSION TRAINING
# --------------------------------------------------

def train_regression_models(
    X_train,
    X_test,
    y_train,
    y_test
):

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
    }

    results = {}

    # Mean-return baseline
    baseline_return = y_train.mean()

    baseline_predictions = np.full(
        len(y_test),
        baseline_return
    )

    results["Mean Baseline"] = {
        "MAE": mean_absolute_error(
            y_test, baseline_predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_test, baseline_predictions
            )
        ),
        "R2 Score": r2_score(
            y_test, baseline_predictions
        )
    }

    for name, model in models.items():

        logging.info(f"Training {name} regressor...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[name] = {
            "MAE": mean_absolute_error(
                y_test, predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, predictions
                )
            ),
            "R2 Score": r2_score(
                y_test, predictions
            )
        }

        filename = (
            name.lower().replace(" ", "_")
            + "_regressor.pkl"
        )

        joblib.dump(
            {
                "model": model,
                "features": list(X_train.columns)
            },
            os.path.join(MODEL_DIR, filename)
        )

        logging.info(f"{name} regressor saved.")

    return results


# --------------------------------------------------
# SAVE EVALUATION REPORT
# --------------------------------------------------

def save_results(
    classification_results,
    regression_results
):

    rows = []

    for name, metrics in classification_results.items():

        rows.append({
            "Model": name,
            "Task": "Classification",
            **metrics
        })

    for name, metrics in regression_results.items():

        rows.append({
            "Model": name,
            "Task": "Regression",
            **metrics
        })

    results_df = pd.DataFrame(rows)

    output_path = os.path.join(
        REPORT_DIR,
        "model_evaluation.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n========== MODEL EVALUATION ==========")
    print(results_df.to_string(index=False))

    logging.info(
        f"Evaluation report saved: {output_path}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    logging.info("Starting optimized ML training...")

    df = load_dataset()

    train_df, test_df = chronological_split(df)

    X_train, X_test = prepare_features(
        train_df,
        test_df
    )

    y_class_train = train_df[
        "Target_Direction"
    ]

    y_class_test = test_df[
        "Target_Direction"
    ]

    y_reg_train = train_df[
        "Target_Next_Return"
    ]

    y_reg_test = test_df[
        "Target_Next_Return"
    ]

    if y_class_train.nunique() < 2:
        raise ValueError(
            "Training data contains only one class."
        )

    if y_class_test.nunique() < 2:
        logging.warning(
            "Test data contains only one class. "
            "Balanced accuracy may be less informative."
        )

    logging.info(
        f"Training features: {X_train.shape[1]}"
    )

    classification_results = train_classification_models(
        X_train,
        X_test,
        y_class_train,
        y_class_test
    )

    regression_results = train_regression_models(
        X_train,
        X_test,
        y_reg_train,
        y_reg_test
    )

    save_results(
        classification_results,
        regression_results
    )

    logging.info(
        "Optimized model training completed successfully."
    )


if __name__ == "__main__":
    main()