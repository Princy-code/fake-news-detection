"""
CLI training script for fake news detection model.

Usage:
    python train.py                           # Train with defaults
    python train.py --model passive_aggressive
    python train.py --model logistic_regression --features 30000
"""

import argparse
import sys
import os

from src.preprocess import load_data, preprocess_dataframe, split_data, add_text_features
from src.model import build_pipeline, train_model, cross_validate, save_model, predict
from src.evaluate import evaluate_model, get_classification_report, get_top_features, compare_models


def main():
    parser = argparse.ArgumentParser(description="Train a fake news detection model")
    parser.add_argument("--data", type=str, default="data/news.csv", help="Path to the dataset CSV")
    parser.add_argument(
        "--model",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "passive_aggressive", "random_forest", "gradient_boosting"],
        help="Classifier to use",
    )
    parser.add_argument("--features", type=int, default=50000, help="Max TF-IDF features")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--output", type=str, default="models/fake_news_model.pkl", help="Output model path")
    parser.add_argument("--compare-all", action="store_true", help="Train and compare all models")
    args = parser.parse_args()

    # Check data exists
    if not os.path.exists(args.data):
        print(f"Error: Dataset not found at '{args.data}'")
        print("Run 'python download_data.py' to download the dataset first.")
        sys.exit(1)

    # Load and preprocess
    print("=" * 60)
    print("FAKE NEWS DETECTION - MODEL TRAINING")
    print("=" * 60)

    print(f"\nLoading data from {args.data}...")
    df = load_data(args.data)
    print(f"  Raw dataset: {len(df)} rows")

    print("Preprocessing...")
    df = preprocess_dataframe(df)
    print(f"  After cleaning: {len(df)} rows")

    # Stats
    label_dist = df["label_encoded"].value_counts()
    print(f"  Label distribution: FAKE={label_dist.get(0, 0)}, REAL={label_dist.get(1, 0)}")

    # Split
    X_train, X_test, y_train, y_test = split_data(df, test_size=args.test_size)
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    if args.compare_all:
        # Train and compare all models
        print("\n" + "=" * 60)
        print("COMPARING ALL MODELS")
        print("=" * 60)

        all_results = {}
        best_f1 = 0
        best_model_name = None
        best_pipeline = None

        for model_name in ["logistic_regression", "passive_aggressive", "random_forest", "gradient_boosting"]:
            print(f"\nTraining {model_name}...")
            pipeline = build_pipeline(model_name=model_name, max_features=args.features)
            pipeline = train_model(pipeline, X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_proba = None
            if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
                y_proba = pipeline.predict_proba(X_test)

            metrics = evaluate_model(y_test, y_pred, y_proba)
            all_results[model_name] = metrics

            print(f"  Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_model_name = model_name
                best_pipeline = pipeline

        # Comparison table
        comparison = compare_models(all_results)
        print("\n" + "=" * 60)
        print("MODEL COMPARISON (sorted by F1)")
        print("=" * 60)
        print(comparison.to_string())

        # Save best model
        print(f"\nBest model: {best_model_name} (F1={best_f1:.4f})")
        save_model(best_pipeline, args.output)
        print(f"Best model saved to {args.output}")

    else:
        # Train single model
        print(f"\nTraining {args.model}...")
        pipeline = build_pipeline(model_name=args.model, max_features=args.features)

        # Cross-validation
        print("Running 5-fold cross-validation...")
        cv_scores = cross_validate(pipeline, X_train, y_train, cv=5)
        print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

        # Train on full training set
        pipeline = train_model(pipeline, X_train, y_train)

        # Evaluate
        y_pred = pipeline.predict(X_test)
        y_proba = None
        if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)

        metrics = evaluate_model(y_test, y_pred, y_proba)

        print("\n" + "=" * 60)
        print("TEST SET RESULTS")
        print("=" * 60)
        for metric, value in metrics.items():
            if value is not None:
                print(f"  {metric:>12}: {value:.4f}")

        print(f"\n{get_classification_report(y_test, y_pred)}")

        # Top features (for linear models)
        features = get_top_features(pipeline, n=15)
        if features["positive"]:
            print("\nTop words indicating REAL news:")
            for word, weight in features["positive"][:10]:
                print(f"  {word:>25}: {weight:+.4f}")

            print("\nTop words indicating FAKE news:")
            for word, weight in features["negative"][:10]:
                print(f"  {word:>25}: {weight:+.4f}")

        # Save
        save_model(pipeline, args.output)
        print(f"\nModel saved to {args.output}")

    print("\nDone! Run 'streamlit run app.py' to launch the web app.")


if __name__ == "__main__":
    main()
