"""Split the abstracts into train, validation and test sets."""

import pandas as pd
from sklearn.model_selection import train_test_split

from docintel import config

LABELS = list(config.CATEGORIES)
SPLIT_DIR = config.PROCESSED_DIR / "classification"


def load_abstracts():
    """Return the text and numeric label of each abstract."""
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    data = metadata[metadata["usage"] == "classification"].copy()
    data["text"] = data["title"] + ". " + data["abstract"]
    data["label"] = data["category"].map(LABELS.index)
    return data[["arxiv_id", "text", "label"]]


def split_data(data, seed=config.RANDOM_SEED):
    """Split into 70% train, 15% validation and 15% test."""
    train, rest = train_test_split(
        data, test_size=0.3, stratify=data["label"], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=seed
    )
    return {"train": train, "validation": validation, "test": test}


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in split_data(load_abstracts()).items():
        part.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} rows, {part['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()