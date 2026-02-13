"""Tests for the evaluation module."""

import numpy as np
import pytest

from src.evaluate import evaluate_model, get_confusion_matrix, get_classification_report, compare_models


class TestEvaluateModel:
    def test_perfect_predictions(self):
        y_true = [0, 1, 0, 1, 0, 1]
        y_pred = [0, 1, 0, 1, 0, 1]
        metrics = evaluate_model(y_true, y_pred)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1"] == 1.0

    def test_worst_predictions(self):
        y_true = [0, 0, 0, 1, 1, 1]
        y_pred = [1, 1, 1, 0, 0, 0]
        metrics = evaluate_model(y_true, y_pred)
        assert metrics["accuracy"] == 0.0

    def test_mixed_predictions(self):
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 1, 0]
        metrics = evaluate_model(y_true, y_pred)
        assert 0 < metrics["accuracy"] < 1


class TestConfusionMatrix:
    def test_shape(self):
        cm = get_confusion_matrix([0, 1, 0, 1], [0, 1, 1, 0])
        assert cm.shape == (2, 2)


class TestClassificationReport:
    def test_contains_labels(self):
        report = get_classification_report([0, 1, 0, 1], [0, 1, 1, 0])
        assert "FAKE" in report
        assert "REAL" in report


class TestCompareModels:
    def test_comparison(self):
        results = {
            "model_a": {"accuracy": 0.9, "f1": 0.88},
            "model_b": {"accuracy": 0.85, "f1": 0.83},
        }
        df = compare_models(results)
        assert df.index[0] == "model_a"  # sorted by f1 descending
