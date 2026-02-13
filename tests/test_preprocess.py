"""Tests for the preprocessing module."""

import pytest
import pandas as pd

from src.preprocess import clean_text, preprocess_dataframe


class TestCleanText:
    def test_lowercase(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_remove_html(self):
        assert clean_text("<p>hello</p>") == "hello"

    def test_remove_urls(self):
        result = clean_text("check http://example.com for details")
        assert "http" not in result
        assert "example" not in result

    def test_remove_digits(self):
        assert clean_text("news from 2024") == "news from"

    def test_remove_punctuation(self):
        result = clean_text("hello, world! how are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string(self):
        assert clean_text(None) == ""
        assert clean_text(123) == ""

    def test_whitespace_normalization(self):
        assert clean_text("hello    world") == "hello world"


class TestPreprocessDataframe:
    def test_basic_preprocessing(self):
        df = pd.DataFrame({
            "text": ["Hello World", "Test Article"],
            "label": ["REAL", "FAKE"],
        })
        result = preprocess_dataframe(df)
        assert "clean_text" in result.columns
        assert "label_encoded" in result.columns
        assert result["label_encoded"].tolist() == [1, 0]

    def test_drops_missing(self):
        df = pd.DataFrame({
            "text": ["Hello", None, "World"],
            "label": ["REAL", "FAKE", None],
        })
        result = preprocess_dataframe(df)
        assert len(result) == 1

    def test_with_title_column(self):
        df = pd.DataFrame({
            "title": ["Breaking News", "Alert"],
            "text": ["Details here", "More info"],
            "label": ["REAL", "FAKE"],
        })
        result = preprocess_dataframe(df)
        assert "combined_text" in result.columns
        assert "breaking" in result["combined_text"].iloc[0]
