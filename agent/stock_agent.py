import os
import logging
import joblib
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "model_features.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models", "saved_models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "reports", "predictions"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Analysis settings
LOOKBACK_DAYS = 10
SUPPORT_RESISTANCE_PERIOD = 20


class StockSentimentAgent:

    def __init__(self):

        logging.info("Initializing Stock Sentiment Agent...")

        model_files = {
            "random_forest_classifier": "random_forest_classifier.pkl",
            "xgboost_classifier": "xgboost_classifier.pkl",
            "random_forest_regressor": "random_forest_regressor.pkl",
            "xgboost_regressor": "xgboost_regressor.pkl"
        }

        self.models = {}

        for name, filename in model_files.items():

            path = os.path.join(MODEL_DIR, filename)

            if not os.path.exists(path):
                raise FileNotFoundError(path)

            self.models[name] = joblib.load(path)

        logging.info("All models loaded successfully.")

    def load_data(self):

        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(DATA_PATH)

        df = pd.read_csv(DATA_PATH)

        df["Date"] = pd.to_datetime(
            df["Date"], errors="coerce"
        )

        df = df.dropna(subset=["Date", "Ticker"])

        return df

    @staticmethod
    def prepare_input(row, expected_features):

        X = row.drop(
            labels=[
                "Date",
                "Target_Next_Return",
                "Target_Direction"
            ],
            errors="ignore"
        ).to_frame().T

        categorical = [
            col for col in ["Ticker", "Exchange"]
            if col in X.columns
        ]

        X = pd.get_dummies(
            X,
            columns=categorical,
            dtype=int
        )

        X = X.select_dtypes(include=[np.number])

        X = X.reindex(
            columns=expected_features,
            fill_value=0
        )

        X = X.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        return X

    @staticmethod
    def find_column(df, possible_names):

        lookup = {
            col.lower().replace("_", "").replace(" ", ""): col
            for col in df.columns
        }

        for name in possible_names:

            key = name.lower().replace("_", "").replace(" ", "")

            if key in lookup:
                return lookup[key]

        return None

    def calculate_market_metrics(self, stock_data):

        stock_data = stock_data.sort_values("Date")

        latest = stock_data.iloc[-1]

        recent = stock_data.tail(SUPPORT_RESISTANCE_PERIOD)

        # Current price
        close_col = self.find_column(
            stock_data, ["Close", "Adj Close"]
        )

        high_col = self.find_column(
            stock_data, ["High"]
        )

        low_col = self.find_column(
            stock_data, ["Low"]
        )

        current_price = (
            float(latest[close_col])
            if close_col and pd.notna(latest[close_col])
            else np.nan
        )

        # Support and resistance from recent trading range
        support = (
            float(pd.to_numeric(recent[low_col], errors="coerce").min())
            if low_col else np.nan
        )

        resistance = (
            float(pd.to_numeric(recent[high_col], errors="coerce").max())
            if high_col else np.nan
        )

        # Sentiment metrics
        sentiment_col = self.find_column(
            stock_data,
            ["Sentiment_Mean", "Mean_Sentiment", "Sentiment_Score"]
        )

        mentions_col = self.find_column(
            stock_data,
            ["Sentiment_Count", "Mention_Count", "Social_Mentions", "Count"]
        )

        positive_col = self.find_column(
            stock_data, ["Positive_Count"]
        )

        negative_col = self.find_column(
            stock_data, ["Negative_Count"]
        )

        cutoff = stock_data["Date"].max() - pd.Timedelta(
            days=LOOKBACK_DAYS
        )

        recent_data = stock_data[
            stock_data["Date"] >= cutoff
        ]

        sentiment_score = (
            float(pd.to_numeric(
                recent_data[sentiment_col], errors="coerce"
            ).mean())
            if sentiment_col else 0.0
        )

        social_mentions = (
            int(pd.to_numeric(
                recent_data[mentions_col], errors="coerce"
            ).fillna(0).sum())
            if mentions_col else 0
        )

        positive_mentions = (
            int(pd.to_numeric(
                recent_data[positive_col], errors="coerce"
            ).fillna(0).sum())
            if positive_col else 0
        )

        negative_mentions = (
            int(pd.to_numeric(
                recent_data[negative_col], errors="coerce"
            ).fillna(0).sum())
            if negative_col else 0
        )

        return {
            "Current_Price": current_price,
            "Support": support,
            "Resistance": resistance,
            "Social_Mentions_10D": social_mentions,
            "Positive_Mentions_10D": positive_mentions,
            "Negative_Mentions_10D": negative_mentions,
            "Average_Sentiment": round(sentiment_score, 4)
        }

    def predict_stock(self, ticker, stock_data):

        stock_data = stock_data.sort_values("Date")

        latest_row = stock_data.iloc[-1]

        predictions = {}
        prepared_inputs = {}

        for name, artifact in self.models.items():

            expected_features = artifact["features"]

            feature_key = tuple(expected_features)

            if feature_key not in prepared_inputs:

                prepared_inputs[feature_key] = self.prepare_input(
                    latest_row,
                    expected_features
                )

            X = prepared_inputs[feature_key]

            prediction = artifact["model"].predict(X)[0]

            predictions[name] = float(prediction)

        rf_direction = predictions["random_forest_classifier"]
        xgb_direction = predictions["xgboost_classifier"]

        direction = (
            "UP"
            if (rf_direction + xgb_direction) / 2 >= 0.5
            else "DOWN"
        )

        predicted_return = float(np.mean([
            predictions["random_forest_regressor"],
            predictions["xgboost_regressor"]
        ]))

        market = self.calculate_market_metrics(stock_data)

        # Transparent heuristic position classification.
        # This is a model classification, not a trading recommendation.
        if direction == "UP" and predicted_return > 0:
            position = "LONG"

        elif direction == "DOWN" and predicted_return < 0:
            position = "SHORT"

        else:
            position = "NEUTRAL"

        return {
            "Ticker": ticker,
            "Exchange": latest_row.get("Exchange", "Unknown"),
            "Latest_Data_Date": latest_row["Date"],
            "Current_Price": market["Current_Price"],
            "Predicted_Direction": direction,
            "Model_Position": position,
            "Predicted_Return_%": round(predicted_return, 4),
            "Support": market["Support"],
            "Resistance": market["Resistance"],
            "Social_Mentions_10D": market["Social_Mentions_10D"],
            "Positive_Mentions_10D": market["Positive_Mentions_10D"],
            "Negative_Mentions_10D": market["Negative_Mentions_10D"],
            "Average_Sentiment": market["Average_Sentiment"],
            "RF_Direction": int(round(rf_direction)),
            "XGB_Direction": int(round(xgb_direction)),
            "RF_Return_%": round(
                predictions["random_forest_regressor"], 4
            ),
            "XGB_Return_%": round(
                predictions["xgboost_regressor"], 4
            )
        }

    def analyze_all_stocks(self):

        logging.info("Loading feature dataset...")

        df = self.load_data()

        stock_groups = {
            ticker: group
            for ticker, group in df.groupby("Ticker")
        }

        results = []

        for ticker, stock_data in stock_groups.items():

            try:

                logging.info(f"Analyzing {ticker}")

                result = self.predict_stock(
                    ticker,
                    stock_data
                )

                results.append(result)

            except Exception as error:

                logging.error(
                    f"Could not analyze {ticker}: {error}"
                )

        if not results:
            raise RuntimeError("No predictions generated.")

        results_df = pd.DataFrame(results)

        # Rank stocks separately for each exchange
        results_df["Mention_Rank"] = (
            results_df.groupby("Exchange")["Social_Mentions_10D"]
            .rank(method="dense", ascending=False)
            .astype(int)
        )

        results_df["Sentiment_Rank"] = (
            results_df.groupby("Exchange")["Average_Sentiment"]
            .rank(method="dense", ascending=False)
            .astype(int)
        )

        results_df = results_df.sort_values(
            ["Exchange", "Mention_Rank", "Sentiment_Rank"]
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            "stock_predictions.csv"
        )

        results_df.to_csv(
            output_path,
            index=False
        )

        # Separate exchange reports
        for exchange, exchange_data in results_df.groupby("Exchange"):

            exchange_path = os.path.join(
                OUTPUT_DIR,
                f"{exchange.lower()}_stock_report.csv"
            )

            exchange_data.to_csv(
                exchange_path,
                index=False
            )

        print("\n========== STOCK ANALYSIS REPORT ==========")

        print(
            results_df.to_string(index=False)
        )

        logging.info(
            f"Prediction report saved: {output_path}"
        )

        return results_df


def main():

    agent = StockSentimentAgent()

    agent.analyze_all_stocks()


if __name__ == "__main__":
    main()