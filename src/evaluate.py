"""
Model evaluation and metrics for fake news detection.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def evaluate_model(y_true, y_pred, y_proba=None) -> dict:
    """Compute all evaluation metrics and return as a dict."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        try:
            if hasattr(y_proba, "ndim") and y_proba.ndim == 2:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
            else:
                metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except (ValueError, IndexError):
            metrics["roc_auc"] = None

    return metrics


def get_confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return the confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def get_classification_report(y_true, y_pred) -> str:
    """Return a formatted classification report."""
    return classification_report(y_true, y_pred, target_names=["FAKE", "REAL"])


def compare_models(results: dict) -> pd.DataFrame:
    """Compare metrics across multiple models.

    Args:
        results: dict of {model_name: metrics_dict}

    Returns:
        DataFrame with models as rows and metrics as columns.
    """
    df = pd.DataFrame(results).T
    df.index.name = "model"
    return df.sort_values("f1", ascending=False)


def get_top_features(pipeline, n: int = 20) -> dict:
    """Extract top positive/negative features from a linear model."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        return {"positive": [], "negative": []}

    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]

    top_positive_idx = np.argsort(coefs)[-n:][::-1]
    top_negative_idx = np.argsort(coefs)[:n]

    return {
        "positive": [(feature_names[i], round(coefs[i], 4)) for i in top_positive_idx],
        "negative": [(feature_names[i], round(coefs[i], 4)) for i in top_negative_idx],
    }
