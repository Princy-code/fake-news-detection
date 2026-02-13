"""
Download the fake news dataset.

This script downloads a well-known fake news dataset for training.
The dataset contains labeled news articles (REAL/FAKE).

Usage:
    python download_data.py
"""

import os
import urllib.request
import zipfile
import csv


DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "news.csv")

# Using a well-known fake news dataset
# Source: https://www.kaggle.com/c/fake-news/data
# Alternative hosted location for easy download
DATASET_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"


def download_dataset():
    """Download the fake news dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(OUTPUT_FILE):
        print(f"Dataset already exists at {OUTPUT_FILE}")
        return

    print(f"Downloading dataset from {DATASET_URL}...")
    try:
        urllib.request.urlretrieve(DATASET_URL, OUTPUT_FILE)
        print(f"Dataset downloaded to {OUTPUT_FILE}")

        # Verify the download
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            row_count = sum(1 for _ in reader)

        print(f"  Columns: {header}")
        print(f"  Rows: {row_count}")
        print("Download complete!")

    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://www.kaggle.com/c/fake-news/data")
        print("2. Download the dataset CSV")
        print(f"3. Place it at: {OUTPUT_FILE}")
        print("4. Ensure it has columns: title, text, label")

        # Create a small sample dataset for testing
        create_sample_dataset()


def create_sample_dataset():
    """Create a small sample dataset for testing purposes."""
    print("\nCreating a small sample dataset for testing...")

    sample_data = [
        ["title", "text", "label"],
        [
            "Scientists Make Breakthrough in Cancer Research",
            "A team of researchers at MIT has published findings showing a new approach to immunotherapy that significantly improved outcomes in clinical trials involving 500 patients. The peer-reviewed study appeared in Nature Medicine.",
            "REAL",
        ],
        [
            "Economy Shows Steady Growth in Q3",
            "The Bureau of Economic Analysis reported that GDP grew at an annual rate of 2.8 percent in the third quarter. Consumer spending and business investment both contributed to the growth, according to official government data.",
            "REAL",
        ],
        [
            "New Study Links Exercise to Improved Mental Health",
            "Researchers at Stanford University found that regular moderate exercise was associated with a 30% reduction in symptoms of anxiety and depression. The longitudinal study followed 10,000 participants over five years.",
            "REAL",
        ],
        [
            "SHOCKING: Secret Government Mind Control Program EXPOSED",
            "You won't BELIEVE what they've been hiding! A leaked document proves that the government has been controlling people's thoughts through chemtrails and 5G towers. Share before they delete this!!!",
            "FAKE",
        ],
        [
            "Miracle Cure THEY Don't Want You to Know About",
            "Big Pharma is HIDING this simple trick that cures ALL diseases! A secret herb found only in the Amazon can cure cancer, diabetes, and even aging. Doctors are FURIOUS that this secret is getting out!",
            "FAKE",
        ],
        [
            "BREAKING: Celebrity Secretly an Alien from Another Planet",
            "Anonymous sources confirm that a major Hollywood celebrity is actually an extraterrestrial being. The evidence is UNDENIABLE when you look at these photos. The mainstream media is covering this up!!!",
            "FAKE",
        ],
        [
            "Federal Reserve Raises Interest Rates by Quarter Point",
            "The Federal Reserve announced a 25 basis point increase in the federal funds rate, bringing it to a range of 5.25% to 5.5%. Chair Powell cited continued inflationary pressures in the housing and services sectors.",
            "REAL",
        ],
        [
            "UN Report Warns of Climate Change Impact on Agriculture",
            "A comprehensive UN report released today warns that global crop yields could decline by up to 25% by 2050 due to climate change. The report analyzed data from 137 countries over four decades.",
            "REAL",
        ],
        [
            "URGENT: Vaccines Cause Mind Control According to Doctor",
            "A brave doctor has FINALLY come forward with the truth about vaccines! They contain nanobots that allow the government to control your mind! Wake up people! This is NOT a conspiracy!!!",
            "FAKE",
        ],
        [
            "World's Oceans Have Been Replaced With Holographic Projections",
            "Insiders say the ocean was drained years ago and replaced with a giant hologram! The fish you eat are actually lab-grown clones! SHARE this before the deep state takes it down!!!",
            "FAKE",
        ],
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(sample_data)

    print(f"Sample dataset created at {OUTPUT_FILE} with {len(sample_data) - 1} examples.")
    print("Note: This is a small demo dataset. For proper training, download the full dataset from Kaggle.")


if __name__ == "__main__":
    download_dataset()
