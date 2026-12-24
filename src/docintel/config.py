"""Shared paths and constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# arXiv categories used as class labels
CATEGORIES = {
    "cs.CL": "Natural Language Processing",
    "cs.CV": "Computer Vision",
    "cs.RO": "Robotics",
    "cs.CR": "Cryptography and Security",
    "cs.DB": "Databases",
}

PDFS_PER_CATEGORY = 16
ABSTRACTS_PER_CATEGORY = 1000
RANDOM_SEED = 42