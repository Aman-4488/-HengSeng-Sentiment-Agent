
import yfinance as yf
import pandas as pd
import os
import logging
import time

# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# --------------------------------------------------
# Project directories
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

os.makedirs(RAW_DATA_DIR, exist_ok=True)

# --------------------------------------------------
# Complete stock universe: HKEX + KRX
# --------------------------------------------------

STOCKS = {
    "HKEX": {
        "0700.HK": "Tencent Holdings",
        "9988.HK": "Alibaba Group",
        "3690.HK": "Meituan",
        "1810.HK": "Xiaomi",
        "1211.HK": "BYD"
    },

    "KRX": {
        "005930.KS": "Samsung Electronics",
        "000660.KS": "SK Hynix",
        "005380.KS": "Hyundai Motor",
        "373220.KS": "LG Energy Solution",
        "000270.KS": "Kia"
    }
}


# --------------------------------------------------
# Collect historical data for one stock
# --------------------------------------------------

def collect_stock_data(ticker, company, exchange,
                       period="1y", interval="1d"):

    try:
        logging.info(f"Fetching {company} ({ticker})...")

        stock = yf.Ticker(ticker)

        # Download historical OHLCV data
        df = stock.history(
            period=period,
            interval=interval,
            auto_adjust=True
        )

        if df.empty:
            logging.warning(f"No data found for {ticker}")
            return None

        # Remove timezone information safely
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # Calculate daily percentage returns
        df["Daily_Return_%"] = df["Close"].pct_change() * 100

        # Add stock identification
        df["Ticker"] = ticker
        df["Company"] = company
        df["Exchange"] = exchange

        # Save individual stock CSV
        filename = f"{ticker.replace('.', '_')}_prices.csv"

        filepath = os.path.join(RAW_DATA_DIR, filename)

        df.to_csv(filepath)

        logging.info(
            f"Saved {ticker}: {len(df)} records"
        )

        return df

    except Exception as e:

        logging.error(
            f"Error collecting {ticker}: {e}"
        )

        return None


# --------------------------------------------------
# Collect data for all configured stocks
# --------------------------------------------------

def collect_multiple_stocks():

    collected_data = {}

    total_stocks = sum(
        len(stocks) for stocks in STOCKS.values()
    )

    logging.info(
        f"Starting collection for {total_stocks} stocks..."
    )

    for exchange, stocks in STOCKS.items():

        logging.info(f"Processing exchange: {exchange}")

        for ticker, company in stocks.items():

            data = collect_stock_data(
                ticker=ticker,
                company=company,
                exchange=exchange
            )

            if data is not None:
                collected_data[ticker] = data

            # Small delay between requests
            time.sleep(1)

    # --------------------------------------------------
    # Collection summary
    # --------------------------------------------------

    logging.info("=" * 50)

    logging.info(
        f"Successfully collected: "
        f"{len(collected_data)}/{total_stocks} stocks"
    )

    logging.info(
        f"Failed collections: "
        f"{total_stocks - len(collected_data)}"
    )

    logging.info(
        f"Raw data directory: {RAW_DATA_DIR}"
    )

    logging.info("=" * 50)

    return collected_data


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":

    collect_multiple_stocks()
