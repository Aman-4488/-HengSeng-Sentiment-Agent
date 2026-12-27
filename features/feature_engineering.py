import os
import glob
import logging
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SENTIMENT_DIR = os.path.join(BASE_DIR, "reports", "sentiment")

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Company names and aliases for matching sentiment data
COMPANY_KEYWORDS = {
    "0700.HK": ["tencent", "騰訊", "腾讯"],
    "9988.HK": ["alibaba", "阿里巴巴"],
    "3690.HK": ["meituan", "美團", "美团"],
    "1810.HK": ["xiaomi", "小米"],
    "1211.HK": ["byd", "比亞迪", "比亚迪"],
    "005930.KS": ["samsung", "삼성전자"],
    "000660.KS": ["sk hynix", "hynix", "하이닉스"],
    "005380.KS": ["hyundai", "현대차"],
    "373220.KS": ["lg energy", "lg에너지솔루션"],
    "000270.KS": ["kia", "기아"]
}


def load_sentiment_data():
    """Load news and discussion sentiment datasets."""

    news_path = os.path.join(SENTIMENT_DIR, "news_sentiment.csv")
    discussion_path = os.path.join(
        SENTIMENT_DIR, "discussion_sentiment.csv"
    )

    news = pd.read_csv(news_path)
    discussions = pd.read_csv(discussion_path)

    news["source"] = "News"
    discussions["source"] = "Discussion"

    return pd.concat([news, discussions], ignore_index=True)


def assign_company(text):
    """Identify the company mentioned in a text record."""

    text = str(text).lower()

    for ticker, keywords in COMPANY_KEYWORDS.items():
        if any(keyword.lower() in text for keyword in keywords):
            return ticker

    return None


def prepare_sentiment_features():
    """Convert sentiment records into company-level daily features."""

    df = load_sentiment_data()

    # Combine available text fields
    text_columns = [
        col for col in ["title", "content", "sentiment_text"]
        if col in df.columns
    ]

    df["combined_text"] = df[text_columns].fillna("").astype(str).agg(
        " ".join, axis=1
    )

    # Identify the company
    df["Ticker"] = df["combined_text"].apply(assign_company)

    # Select the appropriate date column
    df["Date"] = pd.to_datetime(
        df.get("published_date", pd.Series(index=df.index, dtype="object")),
        errors="coerce",
        utc=True
    )

    if "created_at" in df.columns:
        discussion_dates = pd.to_datetime(
            df["created_at"], errors="coerce", utc=True
        )
        df["Date"] = df["Date"].fillna(discussion_dates)

    if "last_reply_at" in df.columns:
        reply_dates = pd.to_datetime(
            df["last_reply_at"], errors="coerce", utc=True
        )
        df["Date"] = df["Date"].fillna(reply_dates)

    df["Date"] = df["Date"].dt.tz_convert(None).dt.normalize()

    # Convert sentiment labels into numerical values
    sentiment_map = {
        "positive": 1,
        "neutral": 0,
        "negative": -1
    }

    df["sentiment_numeric"] = (
        df["sentiment"].astype(str).str.lower().map(sentiment_map)
        if "sentiment" in df.columns
        else np.nan
    )

    if "sentiment_score" in df.columns:
        df["sentiment_numeric"] = df["sentiment_numeric"].fillna(
            pd.to_numeric(df["sentiment_score"], errors="coerce")
        )

    df["sentiment_numeric"] = df["sentiment_numeric"].fillna(0)

    # Keep only records with an identified company and valid date
    df = df.dropna(subset=["Ticker", "Date"])

    if df.empty:
        logging.warning(
            "No company-matched sentiment records found."
        )
        return pd.DataFrame()

    # Aggregate sentiment by company and date
    features = df.groupby(["Ticker", "Date"]).agg(
        Sentiment_Score=("sentiment_numeric", "mean"),
        Sentiment_Count=("sentiment_numeric", "count"),
        Positive_Count=(
            "sentiment_numeric", lambda x: (x > 0).sum()
        ),
        Negative_Count=(
            "sentiment_numeric", lambda x: (x < 0).sum()
        )
    ).reset_index()

    return features


def create_price_features(df):
    """Create technical indicators from historical stock prices."""

    df = df.sort_values("Date").copy()

    # Daily returns
    df["Daily_Return"] = df.groupby("Ticker")["Close"].pct_change()

    # Moving averages
    df["SMA_5"] = df.groupby("Ticker")["Close"].transform(
        lambda x: x.rolling(5).mean()
    )

    df["SMA_10"] = df.groupby("Ticker")["Close"].transform(
        lambda x: x.rolling(10).mean()
    )

    df["SMA_20"] = df.groupby("Ticker")["Close"].transform(
        lambda x: x.rolling(20).mean()
    )

    # Exponential moving average
    df["EMA_10"] = df.groupby("Ticker")["Close"].transform(
        lambda x: x.ewm(span=10, adjust=False).mean()
    )

    # Volatility
    df["Volatility_5"] = df.groupby("Ticker")["Daily_Return"].transform(
        lambda x: x.rolling(5).std()
    )

    # Relative Strength Index (RSI)
    def calculate_rsi(series, period=14):
        delta = series.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)

        return 100 - (100 / (1 + rs))

    df["RSI_14"] = df.groupby("Ticker")["Close"].transform(
        calculate_rsi
    )

    # Volume change
    df["Volume_Change"] = df.groupby("Ticker")["Volume"].pct_change()

    # Prediction target: next day's return
    df["Target_Next_Return"] = (
        df.groupby("Ticker")["Close"].shift(-1) / df["Close"] - 1
    )

    # Target: whether next day's price increases
    df["Target_Direction"] = (
        df["Target_Next_Return"] > 0
    ).astype(int)

    return df


def main():
    logging.info("Starting feature engineering...")

    price_path = os.path.join(PROCESSED_DIR, "prices_clean.csv")

    prices = pd.read_csv(price_path)

    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")

    # Create technical indicators
    prices = create_price_features(prices)

    # Generate sentiment features
    sentiment = prepare_sentiment_features()

    if not sentiment.empty:
        prices = prices.merge(
            sentiment,
            on=["Ticker", "Date"],
            how="left"
        )
    else:
        prices["Sentiment_Score"] = 0
        prices["Sentiment_Count"] = 0
        prices["Positive_Count"] = 0
        prices["Negative_Count"] = 0

    # Fill missing sentiment values
    sentiment_columns = [
        "Sentiment_Score",
        "Sentiment_Count",
        "Positive_Count",
        "Negative_Count"
    ]

    prices[sentiment_columns] = prices[sentiment_columns].fillna(0)

    # Remove rows without a valid prediction target
    prices = prices.dropna(subset=["Target_Next_Return"])

    # Save final dataset
    output_path = os.path.join(
        OUTPUT_DIR, "model_features.csv"
    )

    prices.to_csv(output_path, index=False)

    logging.info("Feature engineering completed.")
    logging.info(f"Final dataset shape: {prices.shape}")
    logging.info(f"Saved dataset: {output_path}")


if __name__ == "__main__":
    main()