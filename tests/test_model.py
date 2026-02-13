"""Tests for the model module."""

import os
import tempfile

import pytest
import numpy as np

from src.model import build_pipeline, train_model, predict, save_model, load_model


SAMPLE_TEXTS = [
    "breaking scientific research shows new findings in medicine",
    "SHOCKING secret government conspiracy exposed click here now",
    "the federal reserve announced interest rate changes today",
    "you wont believe this miracle cure doctors dont want you to know",
    "researchers at university published peer reviewed study results",
    "urgent share this before they delete it wake up people",
]
SAMPLE_LABELS = [1, 0, 1, 0, 1, 0]


class TestBuildPipeline:
    def test_default_pipeline(self):
        pipeline = build_pipeline()
        assert "tfidf" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps

    def test_all_models(self):
        for model_name in ["logistic_regression", "passive_aggressive", "random_forest", "gradient_boosting"]:
            pipeline = build_pipeline(model_name=model_name)
            assert pipeline is not None

    def test_invalid_model(self):
        with pytest.raises(ValueError):
            build_pipeline(model_name="nonexistent_model")


class TestTrainPredict:
    def test_train_and_predict(self):
        pipeline = build_pipeline("logistic_regression", max_features=100)
        pipeline = train_model(pipeline, SAMPLE_TEXTS, SAMPLE_LABELS)
        predictions = predict(pipeline, SAMPLE_TEXTS)
        assert len(predictions) == len(SAMPLE_TEXTS)
        assert all(p in [0, 1] for p in predictions)

    def test_save_and_load(self):
        pipeline = build_pipeline("logistic_regression", max_features=100)
        pipeline = train_model(pipeline, SAMPLE_TEXTS, SAMPLE_LABELS)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pkl")
            save_model(pipeline, path)
            loaded = load_model(path)

            original_preds = predict(pipeline, SAMPLE_TEXTS)
            loaded_preds = predict(loaded, SAMPLE_TEXTS)
            np.testing.assert_array_equal(original_preds, loaded_preds)
