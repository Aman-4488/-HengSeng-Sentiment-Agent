import os
import logging
import pandas as pd
import torch

from transformers import pipeline
from langdetect import detect, DetectorFactory, LangDetectException

# Make language detection reproducible
DetectorFactory.seed = 42

# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)

# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SENTIMENT_DIR = os.path.join(BASE_DIR, "reports", "sentiment")

os.makedirs(SENTIMENT_DIR, exist_ok=True)

# --------------------------------------------------
# MODELS
# --------------------------------------------------

MULTILINGUAL_MODEL = "tabularisai/multilingual-sentiment-analysis"
FINANCIAL_MODEL = "ProsusAI/finbert"

MAX_LENGTH = 256
BATCH_SIZE = 16

DEVICE = 0 if torch.cuda.is_available() else -1


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_sentiment_models():
    """Load both financial and multilingual sentiment models."""

    logging.info("Loading FinBERT financial sentiment model...")

    financial_classifier = pipeline(
        "text-classification",
        model=FINANCIAL_MODEL,
        tokenizer=FINANCIAL_MODEL,
        device=DEVICE
    )

    logging.info("FinBERT loaded successfully.")

    logging.info("Loading multilingual sentiment model...")

    multilingual_classifier = pipeline(
        "text-classification",
        model=MULTILINGUAL_MODEL,
        tokenizer=MULTILINGUAL_MODEL,
        device=DEVICE
    )

    logging.info("Multilingual model loaded successfully.")

    return {
        "financial": financial_classifier,
        "multilingual": multilingual_classifier
    }


# --------------------------------------------------
# LANGUAGE DETECTION
# --------------------------------------------------

def detect_language(text):
    """Detect text language safely."""

    text = str(text).strip()

    if len(text) < 15:
        return "unknown"

    try:
        return detect(text[:1000])

    except LangDetectException:
        return "unknown"

    except Exception:
        return "unknown"


# --------------------------------------------------
# SENTIMENT CLASSIFICATION
# --------------------------------------------------

def classify_sentiment(classifier, texts):
    """Classify texts and calculate normalized sentiment scores."""

    if not texts:
        return []

    predictions = classifier(
        texts,
        batch_size=BATCH_SIZE,
        truncation=True,
        max_length=MAX_LENGTH,
        top_k=None
    )

    results = []

    # Normalize model labels into common sentiment weights
    weights = {
        "VERY NEGATIVE": -1.0,
        "NEGATIVE": -0.5,
        "NEUTRAL": 0.0,
        "POSITIVE": 0.5,
        "VERY POSITIVE": 1.0
    }

    id2label = classifier.model.config.id2label

    for prediction in predictions:

        normalized_predictions = []

        for item in prediction:

            label = item["label"].upper().replace("_", " ")
            label = " ".join(label.split())

            # Handle LABEL_0, LABEL_1, etc.
            if label.startswith("LABEL "):

                label_id = int(label.split(" ")[1])

                label = str(
                    id2label[label_id]
                ).upper().replace("_", " ")

                label = " ".join(label.split())

            # Normalize FinBERT and multilingual labels
            if "NEGATIVE" in label:
                category = "Negative"

                if "VERY" in label:
                    weight = -1.0
                else:
                    weight = -0.5

            elif "POSITIVE" in label:
                category = "Positive"

                if "VERY" in label:
                    weight = 1.0
                else:
                    weight = 0.5

            else:
                category = "Neutral"
                weight = 0.0

            normalized_predictions.append({
                "label": label,
                "category": category,
                "score": float(item["score"]),
                "weight": weight
            })

        best = max(
            normalized_predictions,
            key=lambda x: x["score"]
        )

        # Expected sentiment value between -1 and +1
        sentiment_score = sum(
            item["weight"] * item["score"]
            for item in normalized_predictions
        )

        results.append({
            "sentiment": best["category"],
            "sentiment_confidence": round(best["score"], 4),
            "sentiment_score": round(
                sentiment_score, 4
            )
        })

    return results


# --------------------------------------------------
# DATASET ANALYSIS
# --------------------------------------------------

def analyze_dataset(models, input_file, output_file, dataset_type):
    """Analyse a dataset using the appropriate sentiment model."""

    file_path = os.path.join(PROCESSED_DIR, input_file)

    if not os.path.exists(file_path):

        logging.warning(
            f"Dataset not found: {input_file}"
        )

        return None

    df = pd.read_csv(file_path)

    if "sentiment_text" not in df.columns:

        logging.warning(
            f"sentiment_text column missing in {input_file}"
        )

        return None

    df["sentiment_text"] = (
        df["sentiment_text"]
        .fillna("")
        .astype(str)
    )

    # Remove empty text records
    df = df[
        df["sentiment_text"].str.strip() != ""
    ].copy()

    if df.empty:

        logging.warning(
            f"No valid text found in {input_file}"
        )

        return None

    logging.info(
        f"Analysing {len(df)} records from {input_file}"
    )

    # Detect language for each record
    df["detected_language"] = df["sentiment_text"].apply(
        detect_language
    )

    # Decide which model to use
    if dataset_type == "news":

        # FinBERT is specialized for English financial text.
        # Unknown language falls back to the multilingual model.
        use_financial = (
            df["detected_language"] == "en"
        )

    else:

        # Keep social discussions multilingual.
        use_financial = pd.Series(
            False,
            index=df.index
        )

    df["model_used"] = "multilingual"

    df.loc[
        use_financial,
        "model_used"
    ] = "finbert"

    # Prepare output columns
    sentiment_results = pd.DataFrame(
        index=df.index,
        columns=[
            "sentiment",
            "sentiment_confidence",
            "sentiment_score"
        ]
    )

    # Process records model by model
    for model_name in ["financial", "multilingual"]:

        if model_name == "financial":

            selected_indices = df.index[
                df["model_used"] == "finbert"
            ]

            classifier = models["financial"]

        else:

            selected_indices = df.index[
                df["model_used"] == "multilingual"
            ]

            classifier = models["multilingual"]

        if len(selected_indices) == 0:
            continue

        selected_texts = (
            df.loc[
                selected_indices,
                "sentiment_text"
            ].tolist()
        )

        logging.info(
            f"Using {model_name} model for "
            f"{len(selected_texts)} records."
        )

        predictions = classify_sentiment(
            classifier,
            selected_texts
        )

        prediction_df = pd.DataFrame(
            predictions,
            index=selected_indices
        )

        sentiment_results.loc[
            selected_indices,
            sentiment_results.columns
        ] = prediction_df[
            sentiment_results.columns
        ].values

    # Attach sentiment predictions
    df[
        sentiment_results.columns
    ] = sentiment_results

    # Ensure numeric output columns
    df["sentiment_confidence"] = pd.to_numeric(
        df["sentiment_confidence"],
        errors="coerce"
    )

    df["sentiment_score"] = pd.to_numeric(
        df["sentiment_score"],
        errors="coerce"
    )

    # Save results
    output_path = os.path.join(
        SENTIMENT_DIR,
        output_file
    )

    df.to_csv(
        output_path,
        index=False
    )

    logging.info(
        f"Saved sentiment results: {output_path}"
    )

    # Log model distribution
    logging.info(
        f"Model usage:\n{df['model_used'].value_counts()}"
    )

    # Log sentiment distribution
    logging.info(
        f"Sentiment distribution:\n"
        f"{df['sentiment'].value_counts()}"
    )

    return df


# --------------------------------------------------
# SENTIMENT SUMMARY
# --------------------------------------------------

def generate_summary(news_df, discussion_df):
    """Generate an overall sentiment summary."""

    datasets = []

    if news_df is not None:

        news_copy = news_df.copy()
        news_copy["source"] = "News"

        datasets.append(news_copy)

    if discussion_df is not None:

        discussion_copy = discussion_df.copy()
        discussion_copy["source"] = "Discussion"

        datasets.append(discussion_copy)

    if not datasets:

        logging.warning(
            "No sentiment data available."
        )

        return

    combined = pd.concat(
        datasets,
        ignore_index=True
    )

    summary = (
        combined
        .groupby(
            ["source", "sentiment"],
            dropna=False
        )
        .size()
        .reset_index(name="record_count")
    )

    output_path = os.path.join(
        SENTIMENT_DIR,
        "sentiment_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False
    )

    logging.info(
        "Sentiment summary generated."
    )

    print("\n========== SENTIMENT SUMMARY ==========")

    print(
        summary.to_string(index=False)
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    logging.info(
        "Starting sentiment analysis..."
    )

    # Load both models once
    models = load_sentiment_models()

    # Analyse financial news
    news_df = analyze_dataset(
        models,
        "news_clean.csv",
        "news_sentiment.csv",
        "news"
    )

    # Analyse multilingual social discussions
    discussion_df = analyze_dataset(
        models,
        "discussions_clean.csv",
        "discussion_sentiment.csv",
        "discussion"
    )

    # Generate combined summary
    generate_summary(
        news_df,
        discussion_df
    )

    logging.info(
        "Sentiment analysis completed successfully."
    )


if __name__ == "__main__":
    main()