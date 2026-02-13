"""
Configuration settings for the fake news detection project.
"""

import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_PATH = os.path.join(DATA_DIR, "news.csv")
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "fake_news_model.pkl")

# Model defaults
DEFAULT_MODEL = "logistic_regression"
MAX_TFIDF_FEATURES = 50000
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Text preprocessing
MIN_TEXT_LENGTH = 10
MAX_TEXT_LENGTH = 50000
