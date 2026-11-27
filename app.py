
import time

import pandas as pd
import requests
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Product Review & Sentiment Analyzer",
    page_icon="🛒",
    layout="wide",
)

API_URL = "http://127.0.0.1:5000"
MAX_BATCH_SIZE = 40

st.title("🛒 Product Review & Sentiment Analyzer")
st.caption(
    "Analyze sentiment, product aspects, and potentially suspicious reviews."
)


# =========================================================
# 2. CHECK API CONNECTION
# =========================================================

@st.cache_data(ttl=5, show_spinner=False)
def check_api():
    response = requests.get(
        f"{API_URL}/health",
        timeout=5,
    )
    response.raise_for_status()
    return response.json()


try:
    health = check_api()

    if not health.get("sentiment_model_loaded", False):
        st.error(
            "The sentiment model is not loaded. "
            "Check the Flask terminal."
        )
        st.stop()

    st.success("API connected successfully.")

    if not health.get("suspicious_model_loaded", False):
        st.warning(
            "Suspicious-review model is unavailable. "
            "Sentiment analysis can still run."
        )

except requests.RequestException as error:
    st.error(
        "Cannot connect to the Flask API. "
        "Start api.py first using: py -3.10 api.py"
    )
    st.caption(f"Connection details: {error}")
    st.stop()


# =========================================================
# 3. INPUT HELPERS
# =========================================================

def find_review_column(dataframe):
    possible_columns = [
        "review",
        "reviews",
        "review_text",
        "text",
        "content",
        "comment",
    ]

    column_lookup = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for name in possible_columns:
        if name in column_lookup:
            return column_lookup[name]

    return None


def load_uploaded_file(uploaded_file):
    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        dataframe = pd.read_csv(uploaded_file)
    else:
        dataframe = pd.read_excel(uploaded_file)

    review_column = find_review_column(dataframe)

    if review_column is None:
        raise ValueError(
            "No review column found. Use a column named "
            "'review', 'review_text', 'text', or 'content'."
        )

    reviews = (
        dataframe[review_column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    return [review for review in reviews if review]


# =========================================================
# 4. INPUT INTERFACE
# =========================================================

paste_tab, upload_tab = st.tabs(
    ["✍️ Paste Reviews", "📁 Upload CSV / Excel"]
)

pasted_reviews = []
uploaded_reviews = []

with paste_tab:
    review_text = st.text_area(
        "Enter reviews (one review per line)",
        height=220,
        placeholder=(
            "The camera is excellent but the battery drains quickly.\n"
            "The display is bright and beautiful.\n"
            "The phone is slow and disappointing."
        ),
    )

    pasted_reviews = [
        line.strip()
        for line in review_text.splitlines()
        if line.strip()
    ]

with upload_tab:
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx"],
    )

    if uploaded_file is not None:
        try:
            uploaded_reviews = load_uploaded_file(uploaded_file)
            st.success(
                f"Found {len(uploaded_reviews)} reviews in the file."
            )
        except Exception as error:
            st.error(f"Could not read the file: {error}")


input_method = st.radio(
    "Choose review source",
    ["Pasted reviews", "Uploaded file"],
    horizontal=True,
)

if input_method == "Pasted reviews":
    selected_reviews = pasted_reviews
else:
    selected_reviews = uploaded_reviews


# =========================================================
# 5. BATCH API REQUEST
# =========================================================

def analyze_batch(reviews):
    response = requests.post(
        f"{API_URL}/predict_batch",
        json={"reviews": reviews},
        timeout=180,
    )

    if response.status_code != 200:
        try:
            message = response.json().get("error", response.text)
        except ValueError:
            message = response.text

        raise RuntimeError(
            f"API returned HTTP {response.status_code}: {message}"
        )

    data = response.json()
    return data["results"]


# =========================================================
# 6. ANALYZE BUTTON
# =========================================================

st.divider()

st.write(f"**Reviews selected:** {len(selected_reviews)}")

if len(selected_reviews) > MAX_BATCH_SIZE:
    st.warning(
        f"Please select no more than {MAX_BATCH_SIZE} reviews at once."
    )

if st.button(
    "🔍 Analyze Reviews",
    type="primary",
    disabled=(
        not selected_reviews
        or len(selected_reviews) > MAX_BATCH_SIZE
    ),
):
    try:
        with st.spinner(
            f"Analyzing {len(selected_reviews)} reviews..."
        ):
            start_time = time.perf_counter()
            results = analyze_batch(selected_reviews)
            elapsed = time.perf_counter() - start_time

        dataframe = pd.DataFrame([
            {
                "Review": item["review"],
                "Sentiment": item["sentiment"],
                "Confidence (%)": round(
                    float(item["confidence"]) * 100, 2
                ),
                "Aspects": ", ".join(
                    f"{aspect}: {sentiment}"
                    for aspect, sentiment
                    in item.get("aspects", {}).items()
                ) or "No aspects detected",
                "Review Status": item["review_status"],
            }
            for item in results
        ])

        st.session_state["analysis_results"] = dataframe
        st.session_state["analysis_elapsed"] = elapsed

    except requests.Timeout:
        st.error(
            "The API request timed out. Try fewer reviews or "
            "check whether Flask is still processing."
        )

    except Exception as error:
        st.error(f"Analysis failed: {error}")


# =========================================================
# 7. RESULTS DASHBOARD
# =========================================================

if "analysis_results" in st.session_state:
    dataframe = st.session_state["analysis_results"]
    elapsed = st.session_state.get("analysis_elapsed", 0)

    st.header("📊 Analysis Dashboard")

    total = len(dataframe)
    positive = int((dataframe["Sentiment"] == "Positive").sum())
    negative = int((dataframe["Sentiment"] == "Negative").sum())
    neutral = int((dataframe["Sentiment"] == "Neutral").sum())
    suspicious = int(
        dataframe["Review Status"].str.lower().eq("suspicious").sum()
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Reviews", total)
    col2.metric("Positive", positive)
    col3.metric("Negative", negative)
    col4.metric("Neutral", neutral)
    col5.metric("Potentially Suspicious", suspicious)

    st.caption(
        f"Batch request completed in {elapsed:.2f} seconds. "
        "This timing includes the API request and response."
    )

    st.subheader("Sentiment Distribution")

    sentiment_counts = (
        dataframe["Sentiment"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    )

    st.bar_chart(sentiment_counts)

    st.subheader("Filter Results")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        sentiment_filter = st.multiselect(
            "Filter by sentiment",
            ["Positive", "Negative", "Neutral"],
            default=["Positive", "Negative", "Neutral"],
        )

    with filter_col2:
        status_filter = st.multiselect(
            "Filter by review status",
            ["Normal", "Suspicious", "Model Not Loaded", "Model Error"],
            default=[
                "Normal",
                "Suspicious",
                "Model Not Loaded",
                "Model Error",
            ],
        )

    filtered = dataframe[
        dataframe["Sentiment"].isin(sentiment_filter)
        & dataframe["Review Status"].isin(status_filter)
    ]

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = filtered.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "⬇️ Download Filtered Results as CSV",
        data=csv_data,
        file_name="review_analysis_results.csv",
        mime="text/csv",
    )

    st.subheader("Individual Review Details")

    if not filtered.empty:
        selected_index = st.selectbox(
            "Choose a review",
            options=filtered.index.tolist(),
            format_func=lambda index: (
                str(filtered.loc[index, "Review"])[:100]
            ),
        )

        selected_row = filtered.loc[selected_index]

        st.write("**Review:**", selected_row["Review"])
        st.write("**Sentiment:**", selected_row["Sentiment"])
        st.write(
            "**Confidence:**",
            f"{selected_row['Confidence (%)']:.2f}%",
        )
        st.write("**Aspects:**", selected_row["Aspects"])
        st.write("**Review status:**", selected_row["Review Status"])

    else:
        st.info("No reviews match the selected filters.")

st.divider()
st.caption(
    "Powered by DistilBERT, keyword-based aspect analysis, "
    "suspicious-review classification, and Flask REST API."
)