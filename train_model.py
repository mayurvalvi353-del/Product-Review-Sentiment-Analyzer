
import os
import re
import pickle
import argparse
import inspect

import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)


# =========================================================
# PROJECT PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")
TRAINING_DIR = os.path.join(BASE_DIR, "training_output")

SPAM_MODEL_FILE = os.path.join(BASE_DIR, "spam_model.pkl")
SPAM_VECTORIZER_FILE = os.path.join(BASE_DIR, "spam_vectorizer.pkl")

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

# These IDs must remain consistent between training and API.
ID2LABEL = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

LABEL2ID = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):
    """Clean missing values, URLs and excess whitespace."""

    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# CONVERT RATINGS INTO SENTIMENT LABELS
# =========================================================

def rating_to_label(rating):
    """
    1-2 stars = Negative (0)
    3 stars   = Neutral  (1)
    4-5 stars = Positive (2)
    """

    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(rating) or rating < 1 or rating > 5:
        return None

    if rating <= 2:
        return 0

    if rating == 3:
        return 1

    return 2


# =========================================================
# LOAD AND VALIDATE DATASET
# =========================================================

def load_dataset(file_path, limit=None):

    print("\nLoading dataset:", file_path)

    df = pd.read_csv(file_path)

    print("Total rows in CSV:", len(df))
    print("Available columns:", df.columns.tolist())

    # Find the review-text column.
    text_column = next(
        (
            column for column in ["Text", "Review", "review", "text"]
            if column in df.columns
        ),
        None,
    )

    if text_column is None:
        raise ValueError(
            "Dataset needs a review-text column such as "
            "'Text' or 'Review'."
        )

    # Find the rating column.
    rating_column = next(
        (
            column for column in ["Score", "Rating", "rating", "score"]
            if column in df.columns
        ),
        None,
    )

    if rating_column is None:
        raise ValueError(
            "Dataset needs a rating column such as 'Score' or 'Rating'."
        )

    # Limit rows only when requested.
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be greater than zero.")

        df = df.head(limit).copy()
        print("Using first", len(df), "rows.")

    df = df[[text_column, rating_column]].copy()

    df.columns = ["text", "rating"]

    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["rating"].apply(rating_to_label)

    # Remove invalid ratings and empty reviews.
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.len() > 0].copy()
    df["label"] = df["label"].astype(int)

    # Remove duplicate reviews to reduce repeated examples.
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    if len(df) < 30:
        raise ValueError(
            "Not enough valid reviews. Please use a larger dataset."
        )

    if df["label"].nunique() < 3:
        raise ValueError(
            "The dataset must contain Negative, Neutral and Positive "
            "examples. Check the rating column."
        )

    print("\nFinal usable reviews:", len(df))

    print("\nSentiment label distribution:")
    print(
        df["label"]
        .value_counts()
        .reindex([0, 1, 2], fill_value=0)
        .rename(index=ID2LABEL)
    )

    print("\nSentiment label percentages:")
    print(
        (
            df["label"]
            .value_counts(normalize=True)
            .reindex([0, 1, 2], fill_value=0)
            * 100
        ).round(2).rename(index=ID2LABEL)
    )

    return df[["text", "label"]]


# =========================================================
# SENTIMENT EVALUATION METRICS
# =========================================================

def compute_metrics(eval_prediction):

    predictions, labels = eval_prediction

    # Trainer may return a tuple of model outputs.
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    predicted_ids = np.argmax(predictions, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predicted_ids),
        "precision": precision_score(
            labels, predicted_ids, average="macro", zero_division=0
        ),
        "recall": recall_score(
            labels, predicted_ids, average="macro", zero_division=0
        ),
        "f1": f1_score(
            labels, predicted_ids, average="macro", zero_division=0
        ),
    }


# =========================================================
# TRAIN DISTILBERT SENTIMENT MODEL
# =========================================================

def train_sentiment_model(df):

    print("\n" + "=" * 60)
    print("TRAINING DISTILBERT SENTIMENT MODEL")
    print("=" * 60)

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"],
    )

    print("Training reviews:", len(train_df))
    print("Testing reviews:", len(test_df))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    train_dataset = Dataset.from_pandas(
        train_df.reset_index(drop=True)
    )
    test_dataset = Dataset.from_pandas(
        test_df.reset_index(drop=True)
    )

    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
    )
    test_dataset = test_dataset.map(
        tokenize_function,
        batched=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Support both older and newer Transformers versions.
    training_parameters = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    strategy_name = (
        "eval_strategy"
        if "eval_strategy" in training_parameters
        else "evaluation_strategy"
    )

    args_dict = {
        "output_dir": TRAINING_DIR,
        "num_train_epochs": 2,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "logging_steps": 50,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "report_to": "none",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "seed": 42,
    }

    args_dict[strategy_name] = "epoch"

    # Use FP16 only when a CUDA GPU is available.
    args_dict["fp16"] = torch.cuda.is_available()

    training_args = TrainingArguments(**args_dict)

    trainer_parameters = inspect.signature(Trainer.__init__).parameters

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": test_dataset,
        "compute_metrics": compute_metrics,
    }

    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print("\nStarting model training...")
    trainer.train()

    print("\nEvaluating sentiment model...")
    evaluation = trainer.evaluate()

    os.makedirs(MODEL_DIR, exist_ok=True)

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    # Save a simple report for project documentation.
    report_path = os.path.join(BASE_DIR, "sentiment_metrics.txt")

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("Sentiment Model Evaluation\n")
        file.write("=" * 40 + "\n")

        for key, value in evaluation.items():
            if isinstance(value, (int, float, np.number)):
                file.write(f"{key}: {value}\n")

    print("\nSentiment evaluation results:")

    for key, value in evaluation.items():
        if isinstance(value, (int, float, np.number)):
            print(f"{key}: {value:.4f}")

    # Produce a class-by-class report on the held-out test set.
    predictions_output = trainer.predict(test_dataset)

    predicted_ids = np.argmax(
        predictions_output.predictions, axis=-1
    )
    actual_ids = predictions_output.label_ids

    print("\nClass-wise sentiment report:")
    print(
        classification_report(
            actual_ids,
            predicted_ids,
            labels=[0, 1, 2],
            target_names=["Negative", "Neutral", "Positive"],
            zero_division=0,
        )
    )

    print("Saved sentiment model to:", MODEL_DIR)
    print("Saved metrics to:", report_path)


# =========================================================
# CREATE HEURISTIC SUSPICIOUS-REVIEW LABELS
# =========================================================

def create_suspicious_label(text):
    """
    These are heuristic labels, not verified fake-review labels.
    1 = suspicious according to these rules
    0 = not flagged by these rules
    """

    text = str(text)
    words = text.split()

    exclamation_count = text.count("!")
    uppercase_count = sum(char.isupper() for char in text)

    if len(text.strip()) < 20:
        return 1

    if len(words) < 5:
        return 1

    if exclamation_count >= 5:
        return 1

    if uppercase_count >= 15:
        return 1

    return 0


# =========================================================
# TRAIN SUSPICIOUS-REVIEW CLASSIFIER
# =========================================================

def train_suspicious_review_model(df):

    print("\n" + "=" * 60)
    print("TRAINING SUSPICIOUS-REVIEW CLASSIFIER")
    print("=" * 60)

    texts = df["text"].tolist()

    labels = [
        create_suspicious_label(text)
        for text in texts
    ]

    label_counts = pd.Series(labels).value_counts()

    print("Heuristic labels:")
    print("Not flagged:", int(label_counts.get(0, 0)))
    print("Flagged:", int(label_counts.get(1, 0)))

    if len(set(labels)) < 2:
        raise ValueError(
            "The suspicious-review rules produced only one class. "
            "Review the labeling rules or dataset."
        )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
    )

    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(
        "\nAccuracy against heuristic labels:",
        f"{accuracy_score(y_test, predictions):.4f}",
    )

    print("\nClassification report against heuristic labels:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Not Flagged", "Flagged Suspicious"],
            zero_division=0,
        )
    )

    with open(SPAM_MODEL_FILE, "wb") as file:
        pickle.dump(model, file)

    with open(SPAM_VECTORIZER_FILE, "wb") as file:
        pickle.dump(vectorizer, file)

    print("Saved suspicious-review model:", SPAM_MODEL_FILE)
    print("Saved suspicious-review vectorizer:", SPAM_VECTORIZER_FILE)
    print(
        "Note: this classifier learns the heuristic rules; "
        "its accuracy does not prove real-world fake-review detection."
    )


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train the Product Review & Sentiment Analyzer."
    )

    parser.add_argument(
        "--data",
        default="reviews_50000.csv",
        help="CSV filename inside the project directory.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of rows to use.",
    )

    parser.add_argument(
        "--sentiment-only",
        action="store_true",
        help="Train only the sentiment model.",
    )

    parser.add_argument(
        "--suspicious-only",
        action="store_true",
        help="Train only the suspicious-review classifier.",
    )

    args = parser.parse_args()

    if args.sentiment_only and args.suspicious_only:
        parser.error(
            "Choose either --sentiment-only or --suspicious-only, not both."
        )

    data_path = os.path.join(BASE_DIR, args.data)

    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = load_dataset(data_path, args.limit)

    if not args.suspicious_only:
        train_sentiment_model(df)

    if not args.sentiment_only:
        train_suspicious_review_model(df)

    print("\n" + "=" * 60)
    print("REQUESTED TRAINING TASKS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()