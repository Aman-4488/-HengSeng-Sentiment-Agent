import os
import glob
import logging
import pandas as pd
import re

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)


# Only allow the 10 intended stocks
ALLOWED_TICKERS = {
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "1211.HK",
    "005930.KS", "000660.KS", "005380.KS",
    "373220.KS", "000270.KS"
}


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """Clean unnecessary characters and whitespace."""

    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# NEWS PREPROCESSING
# --------------------------------------------------

def preprocess_news():
    """Clean and combine collected news datasets."""

    files = glob.glob(os.path.join(RAW_DIR, "news_*.csv"))

    if not files:
        logging.warning("No news files found.")
        return

    frames = []

    for file in files:
        try:
            df = pd.read_csv(file)

            if not df.empty:
                frames.append(df)

        except Exception as error:
            logging.warning(f"Could not read {file}: {error}")

    if not frames:
        logging.warning("No valid news datasets found.")
        return

    df = pd.concat(frames, ignore_index=True)

    # Ensure required columns exist
    for column in ["title", "content", "published_date", "url"]:
        if column not in df.columns:
            df[column] = ""

    df["title"] = df["title"].apply(clean_text)
    df["content"] = df["content"].apply(clean_text)

    # Remove duplicate articles
    df = df.drop_duplicates(
        subset=["url"], keep="last"
    )

    df["sentiment_text"] = (
        df["title"] + ". " + df["content"]
    ).str.strip()

    df["published_date"] = pd.to_datetime(
        df["published_date"],
        errors="coerce",
        utc=True
    )

    df = df[df["sentiment_text"].str.len() > 0]

    output = os.path.join(PROCESSED_DIR, "news_clean.csv")

    df.to_csv(output, index=False)

    logging.info(
        f"News preprocessing complete: {len(df)} records"
    )


# --------------------------------------------------
# DISCUSSION PREPROCESSING
# --------------------------------------------------

def preprocess_discussions():
    """Clean LIHKG discussion data."""

    file_path = os.path.join(
        RAW_DIR, "lihkg_discussions.csv"
    )

    if not os.path.exists(file_path):
        logging.warning("LIHKG discussion file not found.")
        return

    df = pd.read_csv(file_path)

    if df.empty:
        logging.warning("Discussion dataset is empty.")
        return

    text_columns = [
        col for col in [
            "title", "content", "own_text", "quoted_text"
        ]
        if col in df.columns
    ]

    if not text_columns:
        logging.warning("No discussion text columns found.")
        return

    df["sentiment_text"] = (
        df[text_columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .apply(clean_text)
    )

    if "thread_id" in df.columns:
        df = df.drop_duplicates(
            subset=["thread_id"], keep="last"
        )

    df = df[df["sentiment_text"].str.len() > 0]

    output = os.path.join(
        PROCESSED_DIR, "discussions_clean.csv"
    )

    df.to_csv(output, index=False)

    logging.info(
        f"Discussion preprocessing complete: {len(df)} records"
    )


# --------------------------------------------------
# PRICE PREPROCESSING
# --------------------------------------------------

def preprocess_prices():
    """Clean and combine the 10 intended stock datasets."""

    files = glob.glob(
        os.path.join(RAW_DIR, "*_prices.csv")
    )

    if not files:
        logging.warning("No stock price files found.")
        return

    frames = []

    for file in files:

        try:
            df = pd.read_csv(file)

            if df.empty:
                continue

            if "Ticker" not in df.columns:
                logging.warning(
                    f"Ticker column missing in {file}"
                )
                continue

            # Exclude unintended stocks
            df["Ticker"] = (
                df["Ticker"].astype(str).str.strip().str.upper()
            )

            df = df[
                df["Ticker"].isin(ALLOWED_TICKERS)
            ].copy()

            if not df.empty:
                frames.append(df)

        except Exception as error:
            logging.warning(
                f"Could not process {file}: {error}"
            )

    if not frames:
        logging.warning("No valid stock price records found.")
        return

    prices = pd.concat(frames, ignore_index=True)

    # Parse dates
    prices["Date"] = pd.to_datetime(
        prices["Date"], errors="coerce"
    )

    # Convert numeric columns
    numeric_columns = [
        "Open", "High", "Low", "Close",
        "Volume", "Daily_Return_%"
    ]

    for column in numeric_columns:

        if column in prices.columns:
            prices[column] = pd.to_numeric(
                prices[column], errors="coerce"
            )

    # Remove invalid records
    prices = prices.dropna(
        subset=["Date", "Close", "Ticker"]
    )

    # Remove duplicates
    prices = prices.drop_duplicates(
        subset=["Date", "Ticker"],
        keep="last"
    )

    prices = prices.sort_values(
        ["Ticker", "Date"]
    )

    output = os.path.join(
        PROCESSED_DIR, "prices_clean.csv"
    )

    prices.to_csv(output, index=False)

    logging.info(
        f"Price preprocessing complete: {len(prices)} records"
    )

    logging.info(
        f"Unique stocks included: {prices['Ticker'].nunique()}"
    )

    logging.info(
        f"Tickers: {sorted(prices['Ticker'].unique().tolist())}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    logging.info("Starting data preprocessing...")

    preprocess_news()
    preprocess_discussions()
    preprocess_prices()

    logging.info("All preprocessing tasks completed.")


if __name__ == "__main__":
    main()