"""Evaluation shared by both classifiers."""

import json

from sklearn.metrics import accuracy_score, f1_score

from docintel import config

RESULTS_DIR = config.PROJECT_ROOT / "evaluation" / "classification"


def compute_metrics(y_true, y_pred):
    """Return accuracy and macro F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def save_results(name, results):
    """Save the results of one model as JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(results, indent=2))