import os
import re
import pickle
import time
import argparse

import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

SPAM_MODEL_FILE = os.path.join(
    BASE_DIR,
    "spam_model.pkl"
)

SPAM_VECTORIZER_FILE = os.path.join(
    BASE_DIR,
    "spam_vectorizer.pkl"
)

RESULT_FILE = os.path.join(
    BASE_DIR,
    "evaluation_results.csv"
)

LATENCY_FILE = os.path.join(
    BASE_DIR,
    "latency_results.csv"
)


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing device:", DEVICE)


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# RATING → SENTIMENT LABEL
# =========================================================

def rating_to_label(rating):

    try:

        rating = float(rating)

        if rating <= 2:
            return 0

        elif rating == 3:
            return 1

        else:
            return 2

    except:

        return None


# =========================================================
# SUSPICIOUS REVIEW LABEL
# =========================================================

def create_suspicious_label(text):

    text_lower = text.lower()

    words = text_lower.split()

    exclamation_count = text.count("!")

    uppercase_count = sum(
        1
        for char in text
        if char.isupper()
    )

    # Same rules used during training

    if len(text) < 20:
        return 1

    if len(words) < 5:
        return 1

    if exclamation_count >= 5:
        return 1

    if uppercase_count >= 15:
        return 1

    return 0


# =========================================================
# LOAD DATASET
# =========================================================

def load_dataset(file_path, limit=None):

    print("\n" + "=" * 60)
    print("LOADING DATASET")
    print("=" * 60)

    df = pd.read_csv(file_path)

    print(
        "Total reviews available:",
        len(df)
    )

    # Limit dataset if required

    if limit is not None and limit < len(df):

        df = df.head(limit)

        print(
            "Using reviews:",
            limit
        )

    # -----------------------------------------------------
    # TEXT COLUMN
    # -----------------------------------------------------

    if "Text" in df.columns:

        df["text"] = df["Text"].fillna("")

    elif "Review" in df.columns:

        df["text"] = df["Review"].fillna("")

    else:

        raise ValueError(
            "Dataset must contain Text or Review column."
        )

    # Clean text

    df["text"] = df["text"].apply(
        clean_text
    )

    # -----------------------------------------------------
    # SENTIMENT LABEL
    # -----------------------------------------------------

    if "Score" in df.columns:

        df["label"] = df["Score"].apply(
            rating_to_label
        )

    else:

        raise ValueError(
            "Dataset must contain Score column."
        )

    # Remove invalid data

    df = df.dropna(
        subset=[
            "text",
            "label"
        ]
    )

    df = df[
        df["text"].str.len() > 0
    ]

    df["label"] = df["label"].astype(int)

    print(
        "Final usable reviews:",
        len(df)
    )

    return df


# =========================================================
# LOAD DISTILBERT MODEL
# =========================================================

def load_sentiment_model():

    print("\n" + "=" * 60)
    print("LOADING DISTILBERT MODEL")
    print("=" * 60)

    if not os.path.exists(MODEL_DIR):

        raise FileNotFoundError(
            f"Model folder not found: {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    model.to(DEVICE)

    model.eval()

    print(
        "Sentiment model loaded successfully."
    )

    return tokenizer, model


# =========================================================
# SENTIMENT PREDICTION
# =========================================================

def predict_sentiment(
    text,
    tokenizer,
    model
):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(
            **inputs
        )

    prediction = torch.argmax(
        outputs.logits,
        dim=-1
    )

    return prediction.item()


# =========================================================
# SENTIMENT MODEL EVALUATION
# =========================================================

def evaluate_sentiment_model(
    df,
    tokenizer,
    model
):

    print("\n" + "=" * 60)
    print("EVALUATING SENTIMENT MODEL")
    print("=" * 60)

    texts = df["text"].tolist()

    actual_labels = df["label"].tolist()

    predictions = []

    print(
        "\nGenerating predictions..."
    )

    for index, text in enumerate(texts):

        prediction = predict_sentiment(
            text,
            tokenizer,
            model
        )

        predictions.append(
            prediction
        )

        if (index + 1) % 100 == 0:

            print(
                f"Processed: {index + 1}/{len(texts)}"
            )

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    precision = precision_score(
        actual_labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n")
    print("=" * 60)
    print("SENTIMENT MODEL PERFORMANCE")
    print("=" * 60)

    print(
        f"Accuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1-Score  : {f1 * 100:.2f}%"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            actual_labels,
            predictions,
            target_names=[
                "Negative",
                "Neutral",
                "Positive"
            ],
            zero_division=0
        )
    )

    results = {
        "Model": "DistilBERT Sentiment",
        "Accuracy (%)": accuracy * 100,
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "F1-Score (%)": f1 * 100
    }

    return results


# =========================================================
# LOAD SUSPICIOUS REVIEW MODEL
# =========================================================

def load_suspicious_model():

    print("\n" + "=" * 60)
    print("LOADING SUSPICIOUS REVIEW MODEL")
    print("=" * 60)

    if not os.path.exists(
        SPAM_MODEL_FILE
    ):

        raise FileNotFoundError(
            f"Missing file: {SPAM_MODEL_FILE}"
        )

    if not os.path.exists(
        SPAM_VECTORIZER_FILE
    ):

        raise FileNotFoundError(
            f"Missing file: {SPAM_VECTORIZER_FILE}"
        )

    with open(
        SPAM_MODEL_FILE,
        "rb"
    ) as f:

        model = pickle.load(f)

    with open(
        SPAM_VECTORIZER_FILE,
        "rb"
    ) as f:

        vectorizer = pickle.load(f)

    print(
        "Suspicious review model loaded successfully."
    )

    return model, vectorizer


# =========================================================
# SUSPICIOUS REVIEW EVALUATION
# =========================================================

def evaluate_suspicious_model(
    df,
    model,
    vectorizer
):

    print("\n" + "=" * 60)
    print("EVALUATING SUSPICIOUS REVIEW MODEL")
    print("=" * 60)

    texts = df["text"].tolist()

    labels = [
        create_suspicious_label(text)
        for text in texts
    ]

    X = vectorizer.transform(
        texts
    )

    predictions = model.predict(
        X
    )

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n")
    print("=" * 60)
    print("SUSPICIOUS REVIEW MODEL PERFORMANCE")
    print("=" * 60)

    print(
        f"Accuracy  : {accuracy * 100:.2f}%"
    )

    print(
        f"Precision : {precision * 100:.2f}%"
    )

    print(
        f"Recall    : {recall * 100:.2f}%"
    )

    print(
        f"F1-Score  : {f1 * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            labels,
            predictions,
            target_names=[
                "Normal",
                "Suspicious"
            ],
            zero_division=0
        )
    )

    results = {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy (%)": accuracy * 100,
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "F1-Score (%)": f1 * 100
    }

    return results


# =========================================================
# SENTIMENT LATENCY
# =========================================================

def measure_sentiment_latency(
    tokenizer,
    model,
    text,
    num_requests=20
):

    print("\n" + "=" * 60)
    print("MEASURING SENTIMENT LATENCY")
    print("=" * 60)

    latency_results = []

    # Warm-up request

    predict_sentiment(
        text,
        tokenizer,
        model
    )

    for i in range(
        num_requests
    ):

        start_time = time.perf_counter()

        predict_sentiment(
            text,
            tokenizer,
            model
        )

        end_time = time.perf_counter()

        latency = (
            end_time - start_time
        ) * 1000

        latency_results.append(
            latency
        )

        print(
            f"Request {i + 1:02d}: "
            f"{latency:.2f} ms"
        )

    average_latency = sum(
        latency_results
    ) / len(
        latency_results
    )

    throughput = (
        1000 / average_latency
    )

    print("\nAverage Latency:")
    print(
        f"{average_latency:.2f} ms"
    )

    print("\nEstimated Throughput:")
    print(
        f"{throughput:.2f} requests/sec"
    )

    return (
        latency_results,
        average_latency,
        throughput
    )


# =========================================================
# SUSPICIOUS MODEL LATENCY
# =========================================================

def measure_suspicious_latency(
    model,
    vectorizer,
    text,
    num_requests=20
):

    print("\n" + "=" * 60)
    print("MEASURING SUSPICIOUS MODEL LATENCY")
    print("=" * 60)

    latency_results = []

    # Warm-up

    X = vectorizer.transform(
        [text]
    )

    model.predict(X)

    for i in range(
        num_requests
    ):

        start_time = time.perf_counter()

        X = vectorizer.transform(
            [text]
        )

        model.predict(X)

        end_time = time.perf_counter()

        latency = (
            end_time - start_time
        ) * 1000

        latency_results.append(
            latency
        )

        print(
            f"Request {i + 1:02d}: "
            f"{latency:.2f} ms"
        )

    average_latency = sum(
        latency_results
    ) / len(
        latency_results
    )

    throughput = (
        1000 / average_latency
    )

    print("\nAverage Latency:")
    print(
        f"{average_latency:.2f} ms"
    )

    print("\nEstimated Throughput:")
    print(
        f"{throughput:.2f} requests/sec"
    )

    return (
        latency_results,
        average_latency,
        throughput
    )


# =========================================================
# SAVE LATENCY RESULTS
# =========================================================

def save_latency_results(
    sentiment_latencies,
    suspicious_latencies
):

    rows = []

    for index, latency in enumerate(
        sentiment_latencies
    ):

        rows.append({
            "Request": index + 1,
            "Sentiment Latency (ms)": latency,
            "Suspicious Model Latency (ms)":
                suspicious_latencies[index]
        })

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        LATENCY_FILE,
        index=False
    )

    print(
        f"\nLatency data saved to:\n{LATENCY_FILE}"
    )


# =========================================================
# SAVE MODEL METRICS
# =========================================================

def save_model_results(
    sentiment_results,
    suspicious_results
):

    results = pd.DataFrame([
        sentiment_results,
        suspicious_results
    ])

    results.to_csv(
        RESULT_FILE,
        index=False
    )

    print(
        f"\nModel results saved to:\n{RESULT_FILE}"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=
        "Evaluate Product Review & Sentiment Analyzer"
    )

    parser.add_argument(
        "--data",
        default="reviews_50000.csv",
        help="Dataset CSV file"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Number of reviews to evaluate"
    )

    parser.add_argument(
        "--requests",
        type=int,
        default=20,
        help="Number of latency test requests"
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # DATASET PATH
    # -----------------------------------------------------

    data_path = os.path.join(
        BASE_DIR,
        args.data
    )

    if not os.path.exists(
        data_path
    ):

        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    df = load_dataset(
        data_path,
        args.limit
    )

    # -----------------------------------------------------
    # LOAD SENTIMENT MODEL
    # -----------------------------------------------------

    tokenizer, sentiment_model = (
        load_sentiment_model()
    )

    # -----------------------------------------------------
    # LOAD SUSPICIOUS MODEL
    # -----------------------------------------------------

    suspicious_model, spam_vectorizer = (
        load_suspicious_model()
    )

    # -----------------------------------------------------
    # MODEL EVALUATION
    # -----------------------------------------------------

    sentiment_results = (
        evaluate_sentiment_model(
            df,
            tokenizer,
            sentiment_model
        )
    )

    suspicious_results = (
        evaluate_suspicious_model(
            df,
            suspicious_model,
            spam_vectorizer
        )
    )

    # -----------------------------------------------------
    # TEST REVIEW
    # -----------------------------------------------------

    test_review = (
        "The product quality is excellent "
        "and the battery lasts a long time."
    )

    # -----------------------------------------------------
    # LATENCY
    # -----------------------------------------------------

    (
        sentiment_latencies,
        sentiment_avg_latency,
        sentiment_throughput
    ) = measure_sentiment_latency(
        tokenizer,
        sentiment_model,
        test_review,
        args.requests
    )

    (
        suspicious_latencies,
        suspicious_avg_latency,
        suspicious_throughput
    ) = measure_suspicious_latency(
        suspicious_model,
        spam_vectorizer,
        test_review,
        args.requests
    )

    # -----------------------------------------------------
    # SAVE LATENCY DATA
    # -----------------------------------------------------

    save_latency_results(
        sentiment_latencies,
        suspicious_latencies
    )

    # -----------------------------------------------------
    # SAVE MODEL RESULTS
    # -----------------------------------------------------

    save_model_results(
        sentiment_results,
        suspicious_results
    )

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FINAL PERFORMANCE SUMMARY")
    print("=" * 70)

    print("\nSENTIMENT MODEL")
    print("-" * 70)

    print(
        f"Accuracy        : "
        f"{sentiment_results['Accuracy (%)']:.2f}%"
    )

    print(
        f"Precision       : "
        f"{sentiment_results['Precision (%)']:.2f}%"
    )

    print(
        f"Recall          : "
        f"{sentiment_results['Recall (%)']:.2f}%"
    )

    print(
        f"F1-Score        : "
        f"{sentiment_results['F1-Score (%)']:.2f}%"
    )

    print(
        f"Average Latency : "
        f"{sentiment_avg_latency:.2f} ms"
    )

    print(
        f"Throughput      : "
        f"{sentiment_throughput:.2f} requests/sec"
    )

    print("\nSUSPICIOUS REVIEW MODEL")
    print("-" * 70)

    print(
        f"Accuracy        : "
        f"{suspicious_results['Accuracy (%)']:.2f}%"
    )

    print(
        f"Precision       : "
        f"{suspicious_results['Precision (%)']:.2f}%"
    )

    print(
        f"Recall          : "
        f"{suspicious_results['Recall (%)']:.2f}%"
    )

    print(
        f"F1-Score        : "
        f"{suspicious_results['F1-Score (%)']:.2f}%"
    )

    print(
        f"Average Latency : "
        f"{suspicious_avg_latency:.2f} ms"
    )

    print(
        f"Throughput      : "
        f"{suspicious_throughput:.2f} requests/sec"
    )

    print("\n")
    print("=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)


# =========================================================
# RUN PROGRAM
# =========================================================

if __name__ == "__main__":

    main()