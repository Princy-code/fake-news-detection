"""
Data preprocessing and feature engineering for fake news detection.
"""

import re
import string

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """Load a CSV dataset and return a DataFrame."""
    df = pd.read_csv(filepath)
    return df


def clean_text(text: str) -> str:
    """Clean a single text string: lowercase, strip HTML, URLs, punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)  # remove HTML tags
    text = re.sub(r"http\S+|www\.\S+", "", text)  # remove URLs
    text = re.sub(r"\d+", "", text)  # remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Clean text column and encode labels."""
    df = df.copy()

    # Drop rows with missing text or label
    df.dropna(subset=[text_col, label_col], inplace=True)

    # Clean the text
    df["clean_text"] = df[text_col].apply(clean_text)

    # If title column exists, combine it with text for richer features
    if "title" in df.columns:
        df["title_clean"] = df["title"].apply(clean_text)
        df["combined_text"] = df["title_clean"] + " " + df["clean_text"]
    else:
        df["combined_text"] = df["clean_text"]

    # Encode labels: REAL=1, FAKE=0
    label_map = {"REAL": 1, "FAKE": 0, "real": 1, "fake": 0, 1: 1, 0: 0}
    df["label_encoded"] = df[label_col].map(label_map)
    df.dropna(subset=["label_encoded"], inplace=True)
    df["label_encoded"] = df["label_encoded"].astype(int)

    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split into train/test sets."""
    X = df["combined_text"]
    y = df["label_encoded"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hand-crafted text features for analysis."""
    df = df.copy()
    df["word_count"] = df["combined_text"].apply(lambda x: len(x.split()))
    df["char_count"] = df["combined_text"].apply(len)
    df["avg_word_length"] = df["char_count"] / df["word_count"].replace(0, 1)
    df["exclamation_count"] = df["text"].apply(lambda x: str(x).count("!"))
    df["question_count"] = df["text"].apply(lambda x: str(x).count("?"))
    df["uppercase_ratio"] = df["text"].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )
    return df
