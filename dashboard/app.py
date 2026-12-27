import os
import sys
import logging

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SENTIMENT_DIR = os.path.join(BASE_DIR, "reports", "sentiment")
PREDICTION_DIR = os.path.join(BASE_DIR, "reports", "predictions")

logging.basicConfig(level=logging.INFO)


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="HengSeng Sentiment Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 HengSeng Sentiment Agent")
st.markdown(
    "### AI-Powered Stock Sentiment Analysis & Price Prediction"
)

st.caption(
    "Monitor HKEX and KRX stocks using market data, "
    "news sentiment, social discussions and machine learning."
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_csv(path):

    if os.path.exists(path):
        return pd.read_csv(path)

    return pd.DataFrame()


prices = load_csv(
    os.path.join(DATA_DIR, "prices_clean.csv")
)

news = load_csv(
    os.path.join(SENTIMENT_DIR, "news_sentiment.csv")
)

discussions = load_csv(
    os.path.join(SENTIMENT_DIR, "discussion_sentiment.csv")
)

predictions = load_csv(
    os.path.join(PREDICTION_DIR, "stock_predictions.csv")
)

summary = load_csv(
    os.path.join(SENTIMENT_DIR, "sentiment_summary.csv")
)


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

if prices.empty:
    st.error(
        "Price data not found. Run the preprocessing pipeline first."
    )
    st.stop()

if predictions.empty:
    st.error(
        "Prediction data not found. Run the stock prediction agent first."
    )
    st.stop()

prices["Date"] = pd.to_datetime(
    prices["Date"], errors="coerce"
)

prices = prices.dropna(subset=["Date", "Ticker"])


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("⚙️ Dashboard Filters")

exchange_options = ["All Exchanges"]

if "Exchange" in prices.columns:
    exchange_options += sorted(
        prices["Exchange"].dropna().unique().tolist()
    )

selected_exchange = st.sidebar.selectbox(
    "Select Exchange",
    exchange_options
)

filtered_prices = prices.copy()

if selected_exchange != "All Exchanges":
    filtered_prices = filtered_prices[
        filtered_prices["Exchange"] == selected_exchange
    ]

available_tickers = sorted(
    filtered_prices["Ticker"].dropna().unique().tolist()
)

if not available_tickers:
    st.warning("No stocks available for this exchange.")
    st.stop()

selected_ticker = st.sidebar.selectbox(
    "Select Stock",
    available_tickers
)


# --------------------------------------------------
# STOCK DATA
# --------------------------------------------------

stock_data = filtered_prices[
    filtered_prices["Ticker"] == selected_ticker
].sort_values("Date")

prediction_data = predictions[
    predictions["Ticker"] == selected_ticker
]

if stock_data.empty:
    st.warning("No historical data available.")
    st.stop()

latest_price = stock_data.iloc[-1]

company_name = (
    latest_price["Company"]
    if "Company" in stock_data.columns
    else selected_ticker
)

current_price = latest_price["Close"]

latest_date = latest_price["Date"].strftime("%d %b %Y")


# --------------------------------------------------
# TOP METRICS
# --------------------------------------------------

st.subheader(f"📊 {company_name} ({selected_ticker})")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest Closing Price",
    f"{current_price:,.2f}"
)

if "Daily_Return_%" in stock_data.columns:
    daily_return = latest_price["Daily_Return_%"]

    col2.metric(
        "Daily Return",
        f"{daily_return:.2f}%"
    )
else:
    col2.metric("Daily Return", "N/A")

col3.metric(
    "Latest Data Date",
    latest_date
)

if not prediction_data.empty:

    prediction = prediction_data.iloc[0]

    direction = prediction["Predicted_Direction"]

    predicted_return = prediction["Predicted_Return_%"]

    col4.metric(
        "ML Predicted Direction",
        direction,
        f"{predicted_return:.4f}% predicted return"
    )

else:
    prediction = None
    col4.metric("ML Prediction", "Unavailable")


st.divider()


# --------------------------------------------------
# HISTORICAL PRICE CHART
# --------------------------------------------------

st.subheader("📈 Historical Stock Price")

fig_price = px.line(
    stock_data,
    x="Date",
    y="Close",
    title=f"{selected_ticker} Closing Price History",
    labels={
        "Date": "Date",
        "Close": "Closing Price"
    }
)

fig_price.update_layout(
    hovermode="x unified",
    height=450
)

st.plotly_chart(
    fig_price,
    use_container_width=True
)


# --------------------------------------------------
# SENTIMENT ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("🧠 Market Sentiment Analysis")


def get_sentiment_counts(data):

    if data.empty or "sentiment" not in data.columns:
        return pd.Series(dtype=int)

    return (
        data["sentiment"]
        .astype(str)
        .str.capitalize()
        .value_counts()
    )


news_counts = get_sentiment_counts(news)
discussion_counts = get_sentiment_counts(discussions)

sentiment_col1, sentiment_col2 = st.columns(2)


with sentiment_col1:

    st.markdown("#### 📰 News Sentiment")

    if not news_counts.empty:

        fig_news = px.pie(
            values=news_counts.values,
            names=news_counts.index,
            hole=0.45,
            title="News Sentiment Distribution"
        )

        st.plotly_chart(
            fig_news,
            use_container_width=True
        )

    else:
        st.info("No news sentiment data available.")


with sentiment_col2:

    st.markdown("#### 💬 Social Discussion Sentiment")

    if not discussion_counts.empty:

        fig_discussion = px.pie(
            values=discussion_counts.values,
            names=discussion_counts.index,
            hole=0.45,
            title="Discussion Sentiment Distribution"
        )

        st.plotly_chart(
            fig_discussion,
            use_container_width=True
        )

    else:
        st.info("No discussion sentiment data available.")


# --------------------------------------------------
# SENTIMENT SUMMARY
# --------------------------------------------------

st.subheader("📋 Overall Sentiment Summary")

if not summary.empty:

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Sentiment summary is unavailable.")


# --------------------------------------------------
# ML PREDICTION DETAILS
# --------------------------------------------------

st.divider()

st.subheader("🤖 Machine Learning Prediction")

if prediction is not None:

    pred_col1, pred_col2, pred_col3 = st.columns(3)

    pred_col1.metric(
        "Final Direction",
        prediction["Predicted_Direction"]
    )

    pred_col2.metric(
        "Random Forest Direction",
        "UP" if prediction["RF_Direction"] == 1 else "DOWN"
    )

    pred_col3.metric(
        "XGBoost Direction",
        "UP" if prediction["XGB_Direction"] == 1 else "DOWN"
    )

    st.markdown("#### Model Return Predictions")

    model_comparison = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Predicted Return (%)": [
            prediction["RF_Return_%"],
            prediction["XGB_Return_%"]
        ]
    })

    fig_models = px.bar(
        model_comparison,
        x="Model",
        y="Predicted Return (%)",
        title="Comparison of Regression Model Predictions",
        text="Predicted Return (%)"
    )

    st.plotly_chart(
        fig_models,
        use_container_width=True
    )

else:
    st.warning("No prediction available for this stock.")


# --------------------------------------------------
# COMPLETE PREDICTION TABLE
# --------------------------------------------------

st.divider()

st.subheader("📊 All Stock Predictions")

if selected_exchange != "All Exchanges":

    exchange_tickers = filtered_prices["Ticker"].unique()

    display_predictions = predictions[
        predictions["Ticker"].isin(exchange_tickers)
    ]

else:
    display_predictions = predictions

st.dataframe(
    display_predictions,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "HengSeng Sentiment Agent | AI-Powered Financial Analytics"
)

st.caption(
    "Disclaimer: Predictions are experimental model outputs, "
    "not guaranteed market outcomes or investment recommendations."
)