"""
Streamlit Web Application for Fake News Detection.

Run with: streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

from src.preprocess import clean_text
from src.model import load_model, build_pipeline, train_model, save_model
from src.preprocess import load_data, preprocess_dataframe, split_data
from src.evaluate import evaluate_model, get_confusion_matrix, get_classification_report, get_top_features

# --- Page Config ---
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Constants ---
MODEL_DIR = "models"
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "fake_news_model.pkl")
DATA_PATH = "data/news.csv"


# --- Styling ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
    }
    .result-card {
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .real-card {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .fake-card {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)


def main():
    # --- Sidebar ---
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Detect Fake News", "Train Model", "Model Insights", "About"])

    if page == "Detect Fake News":
        page_detect()
    elif page == "Train Model":
        page_train()
    elif page == "Model Insights":
        page_insights()
    elif page == "About":
        page_about()


def page_detect():
    """Main detection page."""
    st.markdown('<div class="main-header">Fake News Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Paste a news article below to check if it\'s real or fake</div>', unsafe_allow_html=True)

    # Check if model exists
    if not os.path.exists(DEFAULT_MODEL_PATH):
        st.warning("No trained model found. Please go to the **Train Model** page first to train a model.")
        return

    model = load_model(DEFAULT_MODEL_PATH)

    # Input area
    col1, col2 = st.columns([3, 1])
    with col1:
        article_text = st.text_area(
            "Paste the news article text here:",
            height=250,
            placeholder="Enter the full text of the news article you want to analyze...",
        )
    with col2:
        st.markdown("### Quick Tips")
        st.markdown("""
        - Paste the **full article** for best results
        - Longer text = more accurate prediction
        - Works best with English articles
        """)

    if st.button("Analyze Article", type="primary", use_container_width=True):
        if not article_text.strip():
            st.error("Please enter some text to analyze.")
            return

        with st.spinner("Analyzing..."):
            cleaned = clean_text(article_text)
            prediction = model.predict([cleaned])[0]

            # Get confidence if available
            confidence = None
            if hasattr(model.named_steps["classifier"], "predict_proba"):
                proba = model.predict_proba([cleaned])[0]
                confidence = max(proba)
            elif hasattr(model.named_steps["classifier"], "decision_function"):
                decision = model.decision_function([cleaned])[0]
                confidence = abs(decision)

            # Display result
            if prediction == 1:
                st.markdown(
                    '<div class="result-card real-card">REAL NEWS</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-card fake-card">FAKE NEWS</div>',
                    unsafe_allow_html=True,
                )

            # Confidence display
            if confidence is not None:
                if hasattr(model.named_steps["classifier"], "predict_proba"):
                    st.metric("Confidence", f"{confidence:.1%}")
                else:
                    st.metric("Decision Score (magnitude = confidence)", f"{confidence:.3f}")

            # Show text stats
            st.markdown("---")
            st.markdown("### Article Statistics")
            col_a, col_b, col_c = st.columns(3)
            words = article_text.split()
            col_a.metric("Word Count", len(words))
            col_b.metric("Character Count", len(article_text))
            col_c.metric("Avg Word Length", f"{sum(len(w) for w in words) / max(len(words), 1):.1f}")


def page_train():
    """Model training page."""
    st.markdown("## Train a New Model")

    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at `{DATA_PATH}`. Please run `python download_data.py` first.")
        st.markdown("### Download Instructions")
        st.code("python download_data.py", language="bash")
        return

    # Model selection
    model_name = st.selectbox(
        "Select classifier:",
        ["logistic_regression", "passive_aggressive", "random_forest", "gradient_boosting"],
        index=0,
    )

    max_features = st.slider("Max TF-IDF features:", 5000, 100000, 50000, step=5000)
    test_size = st.slider("Test split ratio:", 0.1, 0.4, 0.2, step=0.05)

    if st.button("Train Model", type="primary"):
        with st.spinner("Loading and preprocessing data..."):
            df = load_data(DATA_PATH)
            df = preprocess_dataframe(df)
            X_train, X_test, y_train, y_test = split_data(df, test_size=test_size)
            st.success(f"Data loaded: {len(X_train)} train / {len(X_test)} test samples")

        with st.spinner(f"Training {model_name}..."):
            pipeline = build_pipeline(model_name=model_name, max_features=max_features)
            pipeline = train_model(pipeline, X_train, y_train)
            st.success("Model trained!")

        with st.spinner("Evaluating..."):
            y_pred = pipeline.predict(X_test)

            y_proba = None
            if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)

            metrics = evaluate_model(y_test, y_pred, y_proba)

            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            col2.metric("Precision", f"{metrics['precision']:.2%}")
            col3.metric("Recall", f"{metrics['recall']:.2%}")
            col4.metric("F1 Score", f"{metrics['f1']:.2%}")

            # Confusion Matrix
            cm = get_confusion_matrix(y_test, y_pred)
            fig = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["FAKE", "REAL"],
                y=["FAKE", "REAL"],
                text_auto=True,
                color_continuous_scale="Blues",
            )
            fig.update_layout(title="Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)

            # Classification report
            st.text("Classification Report:")
            st.text(get_classification_report(y_test, y_pred))

        # Save model
        save_model(pipeline, DEFAULT_MODEL_PATH)
        st.success(f"Model saved to `{DEFAULT_MODEL_PATH}`")


def page_insights():
    """Model insights and feature analysis."""
    st.markdown("## Model Insights")

    if not os.path.exists(DEFAULT_MODEL_PATH):
        st.warning("No trained model found. Train a model first.")
        return

    model = load_model(DEFAULT_MODEL_PATH)

    # Top features
    features = get_top_features(model, n=20)

    if features["positive"] or features["negative"]:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Top Words Indicating REAL News")
            if features["positive"]:
                pos_df = pd.DataFrame(features["positive"], columns=["Word", "Weight"])
                fig = px.bar(pos_df, x="Weight", y="Word", orientation="h", color_discrete_sequence=["#28a745"])
                fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Top Words Indicating FAKE News")
            if features["negative"]:
                neg_df = pd.DataFrame(features["negative"], columns=["Word", "Weight"])
                neg_df["Weight"] = neg_df["Weight"].abs()
                fig = px.bar(neg_df, x="Weight", y="Word", orientation="h", color_discrete_sequence=["#dc3545"])
                fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance is only available for linear models (Logistic Regression, Passive Aggressive).")

    # Dataset stats if available
    if os.path.exists(DATA_PATH):
        st.markdown("---")
        st.markdown("### Dataset Overview")
        df = load_data(DATA_PATH)
        col_a, col_b = st.columns(2)
        col_a.metric("Total Articles", len(df))
        if "label" in df.columns:
            label_counts = df["label"].value_counts()
            fig = px.pie(values=label_counts.values, names=label_counts.index, title="Label Distribution")
            col_b.plotly_chart(fig, use_container_width=True)


def page_about():
    """About page."""
    st.markdown("## About This Project")
    st.markdown("""
    ### Fake News Detector

    This application uses **Natural Language Processing (NLP)** and **Machine Learning**
    to classify news articles as either **Real** or **Fake**.

    #### How It Works

    1. **Text Preprocessing**: Articles are cleaned by removing HTML tags, URLs,
       special characters, and converting to lowercase.

    2. **Feature Extraction**: We use **TF-IDF (Term Frequency-Inverse Document Frequency)**
       to convert text into numerical features. This captures important words and phrases
       that distinguish real from fake news.

    3. **Classification**: A trained ML classifier analyzes the TF-IDF features
       to predict whether the article is real or fake.

    #### Available Models

    | Model | Strengths |
    |-------|-----------|
    | **Logistic Regression** | Fast, interpretable, strong baseline |
    | **Passive Aggressive** | Online learning, good for text streams |
    | **Random Forest** | Handles non-linear patterns |
    | **Gradient Boosting** | High accuracy ensemble method |

    #### Tech Stack

    - **Python** — Core language
    - **scikit-learn** — ML models and pipelines
    - **Streamlit** — Web interface
    - **Plotly** — Interactive visualizations
    - **Pandas** — Data processing

    ---

    *Built for Hackathon 2026*
    """)


if __name__ == "__main__":
    main()
