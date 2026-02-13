# Fake News Detector

A machine learning application that detects whether a news article is **Real** or **Fake** using NLP and text classification. Features a Streamlit web interface for interactive use.

## Project Structure

```
fake-news-detection/
├── app.py                  # Streamlit web application
├── train.py                # CLI training script
├── download_data.py        # Dataset download helper
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── src/
│   ├── preprocess.py       # Text cleaning & feature engineering
│   ├── model.py            # ML pipeline (TF-IDF + classifiers)
│   └── evaluate.py         # Metrics, confusion matrix, feature analysis
├── tests/
│   ├── test_preprocess.py  # Preprocessing tests
│   ├── test_model.py       # Model pipeline tests
│   └── test_evaluate.py    # Evaluation tests
├── notebooks/
│   └── exploration.ipynb   # Data exploration notebook
├── data/                   # Dataset directory (downloaded via script)
└── models/                 # Saved trained models
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python download_data.py
```

This downloads a labeled fake/real news dataset. If the download fails, it creates a small sample dataset for testing.

### 3. Train a model

**Simple (default Logistic Regression):**
```bash
python train.py
```

**Choose a specific model:**
```bash
python train.py --model passive_aggressive
python train.py --model random_forest
python train.py --model gradient_boosting
```

**Compare all models:**
```bash
python train.py --compare-all
```

### 4. Launch the web app

```bash
streamlit run app.py
```

The app opens in your browser with four pages:
- **Detect Fake News** -- Paste any article to classify it
- **Train Model** -- Train models interactively with parameter controls
- **Model Insights** -- See top features and dataset stats
- **About** -- Project explanation

## Available Models

| Model | Best For |
|-------|----------|
| Logistic Regression | Fast training, interpretable results, strong baseline |
| Passive Aggressive | Online/streaming data, fast updates |
| Random Forest | Non-linear patterns, robust to noise |
| Gradient Boosting | Maximum accuracy, ensemble power |

## How It Works

1. **Preprocessing**: Text is cleaned (lowercase, remove HTML/URLs/punctuation/digits)
2. **Feature Extraction**: TF-IDF vectorization with unigrams + bigrams (up to 50K features)
3. **Classification**: Trained classifier predicts Real (1) or Fake (0)
4. **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix

## Running Tests

```bash
pytest tests/ -v
```

## Tech Stack

- **Python 3.10+**
- **scikit-learn** -- ML pipelines, TF-IDF, classifiers
- **Streamlit** -- Interactive web UI
- **Plotly** -- Visualizations
- **Pandas / NumPy** -- Data processing
