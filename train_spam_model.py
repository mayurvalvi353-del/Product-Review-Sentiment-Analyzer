import os
import re
import pickle

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(
    BASE_DIR,
    "reviews_50000.csv"
)

SPAM_MODEL_FILE = os.path.join(
    BASE_DIR,
    "spam_model.pkl"
)

SPAM_VECTORIZER_FILE = os.path.join(
    BASE_DIR,
    "spam_vectorizer.pkl"
)


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# CREATE SUSPICIOUS REVIEW LABEL
# =========================================================

def create_suspicious_label(text):

    text = str(text)

    word_count = len(
        text.split()
    )

    exclamation_count = text.count("!")

    uppercase_count = sum(
        1 for c in text
        if c.isupper()
    )

    # Potentially suspicious patterns
    if (
        word_count < 5
        or word_count < 20 and exclamation_count >= 3
        or exclamation_count >= 5
        or uppercase_count >= 15
    ):
        return 1

    return 0


# =========================================================
# MAIN
# =========================================================

print("\n========================================")
print("Training Suspicious Review Model")
print("========================================")


# Load dataset
print("\nLoading dataset...")

df = pd.read_csv(
    DATA_FILE
)

# Use only 5,000 reviews for faster training
df = df.head(5000)

print(
    "Reviews used:",
    len(df)
)


# Check Text column
if "Text" not in df.columns:

    raise ValueError(
        "The dataset does not contain a 'Text' column."
    )


# Clean text
print("\nCleaning reviews...")

df["clean_text"] = df["Text"].fillna(
    ""
).apply(clean_text)


# Create suspicious labels
print("Creating suspicious-review labels...")

df["suspicious"] = df["Text"].apply(
    create_suspicious_label
)


print(
    "\nNormal reviews:",
    (df["suspicious"] == 0).sum()
)

print(
    "Suspicious reviews:",
    (df["suspicious"] == 1).sum()
)


# =========================================================
# TF-IDF
# =========================================================

print("\nCreating TF-IDF vectorizer...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2
)

X = vectorizer.fit_transform(
    df["clean_text"]
)

y = df["suspicious"]


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================================
# TRAIN MODEL
# =========================================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)


# =========================================================
# TEST MODEL
# =========================================================

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    f"\nModel Accuracy: {accuracy:.4f}"
)


# =========================================================
# SAVE MODEL
# =========================================================

print("\nSaving model...")

with open(
    SPAM_MODEL_FILE,
    "wb"
) as f:

    pickle.dump(
        model,
        f
    )


print(
    "Saved:",
    SPAM_MODEL_FILE
)


# =========================================================
# SAVE VECTORIZER
# =========================================================

with open(
    SPAM_VECTORIZER_FILE,
    "wb"
) as f:

    pickle.dump(
        vectorizer,
        f
    )


print(
    "Saved:",
    SPAM_VECTORIZER_FILE
)


print("\n========================================")
print("Training completed successfully!")
print("========================================")