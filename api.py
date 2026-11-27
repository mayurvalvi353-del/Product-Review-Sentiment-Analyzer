
import os
import re
import pickle

import torch
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")
SPAM_MODEL_FILE = os.path.join(BASE_DIR, "spam_model.pkl")
SPAM_VECTORIZER_FILE = os.path.join(BASE_DIR, "spam_vectorizer.pkl")

MAX_BATCH_SIZE = 40
MAX_REVIEW_LENGTH = 10000
MAX_TOKEN_LENGTH = 128

app = Flask(__name__)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# LOAD SENTIMENT MODEL
# =========================================================

sentiment_model = None
tokenizer = None

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    sentiment_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    sentiment_model.to(device)
    sentiment_model.eval()

    print("\nSentiment model loaded successfully.")
    print("Model directory:", MODEL_DIR)
    print("Number of classes:", sentiment_model.config.num_labels)
    print("Model label mapping:", sentiment_model.config.id2label)
    print("Device:", device)

    if sentiment_model.config.num_labels != 3:
        print(
            "WARNING: Expected three sentiment classes. "
            "Retrain using the updated train_model.py."
        )

except Exception as error:
    sentiment_model = None
    tokenizer = None
    print("Error loading sentiment model:", error)


# =========================================================
# LOAD SUSPICIOUS-REVIEW MODEL
# =========================================================

spam_model = None
spam_vectorizer = None

try:
    if (
        os.path.isfile(SPAM_MODEL_FILE)
        and os.path.isfile(SPAM_VECTORIZER_FILE)
    ):
        with open(SPAM_MODEL_FILE, "rb") as file:
            spam_model = pickle.load(file)

        with open(SPAM_VECTORIZER_FILE, "rb") as file:
            spam_vectorizer = pickle.load(file)

        print("Suspicious-review classifier loaded successfully.")

    else:
        print("Suspicious-review model files were not found.")

except Exception as error:
    spam_model = None
    spam_vectorizer = None
    print("Error loading suspicious-review model:", error)


# =========================================================
# ASPECT KEYWORDS
# =========================================================

ASPECT_KEYWORDS = {
    "Battery": [
        "battery", "backup", "charging", "charge", "drain"
    ],
    "Display": [
        "display", "screen", "brightness", "resolution"
    ],
    "Camera": [
        "camera", "photo", "picture", "selfie"
    ],
    "Build": [
        "build", "design", "body", "material"
    ],
    "Performance": [
        "performance", "speed", "processor", "lag", "slow"
    ],
    "Price": [
        "price", "cost", "expensive", "cheap", "value"
    ],
}

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "best", "awesome",
    "love", "nice", "perfect", "fast", "clear", "smooth",
    "durable", "affordable", "impressive", "comfortable",
    "reliable", "beautiful", "wonderful", "fantastic",
}

NEGATIVE_WORDS = {
    "bad", "poor", "worst", "terrible", "awful", "slow",
    "hate", "disappointing", "expensive", "drains", "weak",
    "broken", "laggy", "short", "faulty", "unreliable",
    "useless", "defective", "horrible", "waste",
}

NEGATIONS = {
    "not", "never", "no", "hardly", "isn't", "wasn't",
    "don't", "doesn't", "didn't", "cannot",
}


# =========================================================
# ASPECT-BASED SENTIMENT ANALYSIS
# =========================================================

def analyze_aspects(review):
    """
    Simple keyword-based aspect analysis.

    This is separate from the DistilBERT overall sentiment model.
    """

    results = {}

    sentences = re.split(r"[.!?;\n]+", review.lower())

    for aspect, keywords in ASPECT_KEYWORDS.items():
        aspect_sentiments = []

        for sentence in sentences:
            words = re.findall(
                r"[a-z]+(?:'[a-z]+)?",
                sentence
            )

            contains_aspect = any(
                re.search(
                    r"\b" + re.escape(keyword) + r"\b",
                    sentence
                )
                for keyword in keywords
            )

            if not contains_aspect:
                continue

            positive_count = 0
            negative_count = 0

            for index, word in enumerate(words):
                previous_words = words[max(0, index - 3):index]

                negated = any(
                    token in NEGATIONS
                    for token in previous_words
                )

                if word in POSITIVE_WORDS:
                    if negated:
                        negative_count += 1
                    else:
                        positive_count += 1

                elif word in NEGATIVE_WORDS:
                    if negated:
                        positive_count += 1
                    else:
                        negative_count += 1

            if positive_count > negative_count:
                aspect_sentiments.append("Positive")

            elif negative_count > positive_count:
                aspect_sentiments.append("Negative")

            elif positive_count > 0 and negative_count > 0:
                aspect_sentiments.append("Mixed")

            else:
                aspect_sentiments.append("Neutral")

        if not aspect_sentiments:
            continue

        # Combine results when an aspect appears in multiple sentences.
        unique_sentiments = set(aspect_sentiments)

        if (
            "Positive" in unique_sentiments
            and "Negative" in unique_sentiments
        ):
            results[aspect] = "Mixed"

        elif "Mixed" in unique_sentiments:
            results[aspect] = "Mixed"

        elif "Negative" in unique_sentiments:
            results[aspect] = "Negative"

        elif "Positive" in unique_sentiments:
            results[aspect] = "Positive"

        else:
            results[aspect] = "Neutral"

    return results


# =========================================================
# DETERMINE SENTIMENT LABEL
# =========================================================

def get_sentiment_label(class_id):
    """
    Use saved model labels when they are meaningful.
    Otherwise use the explicit label order from train_model.py.
    """

    configured_labels = sentiment_model.config.id2label

    # Transformers configurations may store keys as strings or integers.
    label = configured_labels.get(
        class_id,
        configured_labels.get(str(class_id), "")
    )

    normalized_label = str(label).strip().lower()

    # Recognize explicit sentiment names in the model configuration.
    if "negative" in normalized_label:
        return "Negative"

    if "neutral" in normalized_label:
        return "Neutral"

    if "positive" in normalized_label:
        return "Positive"

    # Fallback for generic names such as LABEL_0.
    fallback_labels = {
        0: "Negative",
        1: "Neutral",
        2: "Positive",
    }

    return fallback_labels.get(class_id, "Unknown")


# =========================================================
# PREDICT SENTIMENT FOR MULTIPLE REVIEWS
# =========================================================

def predict_sentiments(reviews):

    if sentiment_model is None or tokenizer is None:
        raise RuntimeError(
            "Sentiment model is not loaded. "
            "Check the model folder and restart the API."
        )

    if sentiment_model.config.num_labels != 3:
        raise RuntimeError(
            "This API expects a three-class sentiment model. "
            "Run the updated train_model.py first."
        )

    inputs = tokenizer(
        reviews,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = sentiment_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

        predictions = torch.argmax(
            probabilities,
            dim=-1
        )

    results = []

    for index, class_id in enumerate(predictions.tolist()):
        sentiment = get_sentiment_label(class_id)

        confidence = float(
            probabilities[index, class_id].item()
        )

        # Terminal diagnostics help investigate classification problems.
        print(
            f"Sentiment prediction: {sentiment} | "
            f"Class ID: {class_id} | "
            f"Confidence: {confidence:.4f} | "
            f"Probabilities: "
            f"{probabilities[index].detach().cpu().tolist()}"
        )

        results.append({
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
        })

    return results


# =========================================================
# SUSPICIOUS-REVIEW DETECTION
# =========================================================

def detect_suspicious_review(review):

    if spam_model is None or spam_vectorizer is None:
        return "Model Not Loaded"

    try:
        review_vector = spam_vectorizer.transform([review])

        prediction = spam_model.predict(review_vector)[0]

        # The training code uses 1 = flagged, 0 = not flagged.
        if str(prediction).strip().lower() in (
            "1", "true", "suspicious"
        ):
            return "Suspicious"

        return "Normal"

    except Exception as error:
        app.logger.exception(
            "Suspicious-review prediction failed: %s",
            error
        )
        return "Model Error"


# =========================================================
# ANALYZE REVIEWS
# =========================================================

def analyze_reviews(reviews):

    sentiment_results = predict_sentiments(reviews)

    results = []

    for review, sentiment_result in zip(
        reviews,
        sentiment_results
    ):
        results.append({
            "review": review,
            "sentiment": sentiment_result["sentiment"],
            "confidence": sentiment_result["confidence"],
            "aspects": analyze_aspects(review),
            "review_status": detect_suspicious_review(review),
        })

    return results


# =========================================================
# VALIDATE REVIEW INPUT
# =========================================================

def validate_review(value):

    if not isinstance(value, str):
        return None, "Each review must be text."

    review = value.strip()

    if not review:
        return None, "Review cannot be empty."

    if len(review) > MAX_REVIEW_LENGTH:
        return None, (
            f"Review cannot exceed {MAX_REVIEW_LENGTH} characters."
        )

    return review, None


# =========================================================
# HOME ENDPOINT
# =========================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "project": "Product Review & Sentiment Analyzer",
        "status": "API is running",
        "version": "3.0",
        "endpoints": [
            "/",
            "/health",
            "/predict",
            "/predict_batch",
        ],
    })


# =========================================================
# HEALTH ENDPOINT
# =========================================================

@app.route("/health", methods=["GET"])
def health():

    sentiment_loaded = (
        sentiment_model is not None
        and tokenizer is not None
        and sentiment_model.config.num_labels == 3
    )

    suspicious_loaded = (
        spam_model is not None
        and spam_vectorizer is not None
    )

    response = {
        "status": "healthy" if sentiment_loaded else "degraded",
        "sentiment_model_loaded": sentiment_loaded,
        "suspicious_model_loaded": suspicious_loaded,
        "device": str(device),
    }

    return jsonify(response), (
        200 if sentiment_loaded else 503
    )


# =========================================================
# SINGLE-REVIEW ENDPOINT
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    if not request.is_json:
        return jsonify({
            "error": "Send request data as JSON."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or "review" not in data:
        return jsonify({
            "error": "Please provide a review field."
        }), 400

    review, error = validate_review(data["review"])

    if error:
        return jsonify({"error": error}), 400

    try:
        result = analyze_reviews([review])[0]
        return jsonify(result)

    except Exception as error:
        app.logger.exception(
            "Single-review prediction failed"
        )

        return jsonify({
            "error": str(error)
        }), 500


# =========================================================
# BATCH-REVIEW ENDPOINT
# =========================================================

@app.route("/predict_batch", methods=["POST"])
def predict_batch():

    if not request.is_json:
        return jsonify({
            "error": "Send request data as JSON."
        }), 400

    data = request.get_json(silent=True)

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("reviews"), list)
    ):
        return jsonify({
            "error": "Provide a JSON list named 'reviews'."
        }), 400

    raw_reviews = data["reviews"]

    if not raw_reviews:
        return jsonify({
            "error": "The reviews list cannot be empty."
        }), 400

    if len(raw_reviews) > MAX_BATCH_SIZE:
        return jsonify({
            "error": f"Maximum {MAX_BATCH_SIZE} reviews per request."
        }), 400

    reviews = []

    errors = []

    for index, value in enumerate(raw_reviews):
        review, error = validate_review(value)

        if error:
            errors.append({
                "index": index,
                "error": error,
            })
        else:
            reviews.append(review)

    if errors:
        return jsonify({
            "error": "One or more reviews are invalid.",
            "invalid_reviews": errors,
        }), 400

    try:
        results = analyze_reviews(reviews)

        return jsonify({
            "count": len(results),
            "results": results,
        })

    except Exception as error:
        app.logger.exception(
            "Batch-review prediction failed"
        )

        return jsonify({
            "error": str(error)
        }), 500


# =========================================================
# START FLASK SERVER
# =========================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("PRODUCT REVIEW & SENTIMENT ANALYZER")
    print("Flask REST API")
    print("=" * 55)

    print("Project directory:", BASE_DIR)
    print("Sentiment model folder exists:", os.path.isdir(MODEL_DIR))
    print("Suspicious model exists:", os.path.isfile(SPAM_MODEL_FILE))
    print("Vectorizer exists:", os.path.isfile(SPAM_VECTORIZER_FILE))
    print("Running device:", device)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )