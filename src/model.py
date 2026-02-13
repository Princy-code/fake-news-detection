"""
ML model training pipeline for fake news detection.

Supports multiple classifiers:
- Logistic Regression (fast, interpretable — good baseline)
- Passive Aggressive Classifier (online learning, good for text)
- Random Forest (ensemble, handles non-linear patterns)
"""

import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score


MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "passive_aggressive": PassiveAggressiveClassifier(max_iter=1000, C=1.0, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=50, random_state=42, n_jobs=-1),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=150, max_depth=5, random_state=42),
}


def build_pipeline(model_name: str = "logistic_regression", max_features: int = 50000) -> Pipeline:
    """Build a TF-IDF + classifier pipeline."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose from: {list(MODELS.keys())}")

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    classifier = MODELS[model_name]

    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier),
    ])

    return pipeline


def train_model(pipeline: Pipeline, X_train, y_train):
    """Train the pipeline on training data."""
    pipeline.fit(X_train, y_train)
    return pipeline


def cross_validate(pipeline: Pipeline, X, y, cv: int = 5):
    """Run cross-validation and return scores."""
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores


def predict(pipeline: Pipeline, texts):
    """Predict labels for new texts."""
    return pipeline.predict(texts)


def predict_proba(pipeline: Pipeline, texts):
    """Predict probabilities (only for models that support it)."""
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        return pipeline.predict_proba(texts)
    else:
        # For PassiveAggressive, use decision function as confidence proxy
        decision = pipeline.decision_function(texts)
        return decision


def save_model(pipeline: Pipeline, filepath: str):
    """Save a trained pipeline to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(pipeline, f)


def load_model(filepath: str) -> Pipeline:
    """Load a trained pipeline from disk."""
    with open(filepath, "rb") as f:
        return pickle.load(f)
