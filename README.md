# HengSeng Sentiment Agent

### AI-Powered Stock Sentiment Analysis & Price Prediction for HKEX and KRX Markets

HengSeng Sentiment Agent is an AI-powered financial analysis system designed to analyze stock market sentiment and predict short-term stock price movements across the **Hong Kong Stock Exchange (HKEX)** and **Korea Exchange (KRX)**.

The system integrates financial news, social discussions, historical stock prices, multilingual sentiment analysis, and machine learning models to generate stock-level insights and predictions.

It combines Natural Language Processing (NLP), financial data analysis, and predictive modeling in an interactive Streamlit dashboard.

---

## Key Features

- **Multi-Market Analysis:** Supports selected stocks from HKEX and KRX.
- **Financial News Collection:** Collects financial news using the Exa API.
- **Social Discussion Collection:** Retrieves public stock-market discussions using Apify.
- **Multilingual Sentiment Analysis:** Uses a multilingual Hugging Face sentiment model to classify text as Positive, Negative, or Neutral.
- **Historical Stock Data:** Collects historical stock prices using Yahoo Finance.
- **Feature Engineering:** Generates technical indicators, including moving averages, RSI, volatility, and daily returns.
- **Machine Learning Predictions:** Uses Random Forest and XGBoost for classification and regression.
- **Stock Analysis Agent:** Combines model predictions to generate stock-level analysis reports.
- **Interactive Dashboard:** Provides visual insights into stock prices, sentiment, and predictions using Streamlit.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Collection | Exa API, Apify, Yahoo Finance |
| Data Processing | Pandas, NumPy |
| NLP & Sentiment Analysis | Hugging Face Transformers, PyTorch |
| Machine Learning | Scikit-learn, XGBoost |
| Model Storage | Joblib |
| Dashboard | Streamlit, Plotly |
| Environment Management | Python Virtual Environment |

---

## System Architecture

The project follows a modular data-processing and prediction pipeline:

1. **Data Collection**
   - Financial news through Exa.
   - Social discussions through Apify.
   - Historical stock prices through Yahoo Finance.

2. **Data Preprocessing**
   - Cleans and combines collected datasets.
   - Removes duplicate records.
   - Processes dates, text, and numerical values.

3. **Sentiment Analysis**
   - Applies multilingual NLP models.
   - Classifies news and discussions into sentiment categories.
   - Generates numerical sentiment scores.

4. **Feature Engineering**
   - Combines market prices and sentiment information.
   - Calculates technical indicators.
   - Creates next-period prediction targets.

5. **Model Training and Evaluation**
   - Trains Random Forest and XGBoost classifiers and regressors.
   - Uses chronological train-test splitting.
   - Evaluates classification and regression performance.

6. **Stock Analysis Agent**
   - Loads trained models.
   - Generates stock-level predictions.
   - Combines model outputs into a prediction report.

7. **Visualization**
   - Displays market information, sentiment analysis, and predictions through a Streamlit dashboard.

---

## Project Structure

```text
HengSeng-Sentiment-Agent/
│
├── agent/
│   └── stock_agent.py
│
├── config/
│   └── settings.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── features/
│   ├── preprocessing.py
│   └── feature_engineering.py
│
├── ingestion/
│   ├── price_collector.py
│   ├── exa_news.py
│   └── apify_scraper.py
│
├── models/
│   ├── sentiment_analyzer.py
│   ├── price_predictor.py
│   └── saved_models/
│
├── reports/
│   ├── predictions/
│   └── sentiment/
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/HengSeng-Sentiment-Agent.git
```

```bash
cd HengSeng-Sentiment-Agent
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Credentials

Create a `.env` file in the project root.

Add the following credentials:

```env
EXA_API_KEY=your_exa_api_key
APIFY_API_TOKEN=your_apify_api_token
APIFY_ACTOR_ID=your_apify_actor_id
```

Replace the placeholders with your own API credentials.

**Important:** Never upload your `.env` file or expose API credentials publicly.

---

## Running the Project

Run the following scripts from the project root in the specified order.

### Step 1: Collect Historical Stock Prices

```bash
python ingestion/price_collector.py
```

### Step 2: Collect Financial News

```bash
python ingestion/exa_news.py
```

### Step 3: Collect Social Discussions

```bash
python ingestion/apify_scraper.py
```

### Step 4: Preprocess Collected Data

```bash
python features/preprocessing.py
```

### Step 5: Perform Sentiment Analysis

```bash
python models/sentiment_analyzer.py
```

### Step 6: Generate Machine Learning Features

```bash
python features/feature_engineering.py
```

### Step 7: Train and Evaluate Machine Learning Models

```bash
python models/price_predictor.py
```

### Step 8: Generate Stock Predictions

```bash
python agent/stock_agent.py
```

### Step 9: Launch the Interactive Dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will be available at:

`http://localhost:8501`

---

## Machine Learning Models

The project uses two machine learning algorithms for both classification and regression tasks.

| Model | Task | Purpose |
|---|---|---|
| Random Forest | Classification | Predicts stock price direction |
| XGBoost | Classification | Predicts stock price direction |
| Random Forest | Regression | Estimates next-period returns |
| XGBoost | Regression | Estimates next-period returns |

The models are evaluated using:

**Classification Metrics**
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score

**Regression Metrics**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

A chronological train-test split is used to evaluate model performance on later observations.

---

## Generated Outputs

The system generates the following reports:

**Sentiment Reports**
- `news_sentiment.csv`
- `discussion_sentiment.csv`
- `sentiment_summary.csv`

**Prediction Reports**
- `model_evaluation.csv`
- `stock_predictions.csv`

These reports provide sentiment classifications, model evaluation results, and stock-level predictions.

---

## Disclaimer

This project is developed for educational, research, and experimental purposes.

Machine learning predictions are subject to uncertainty and should not be considered guaranteed forecasts or financial advice. Model performance depends on data quality, market conditions, and the available historical observations.

---

## Author

**Aman Kumar**

GitHub: https://github.com/Aman-4488

LinkedIn: https://www.linkedin.com/in/aman-kumar-465763328/