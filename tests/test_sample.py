import pandas as pd

from docintel.sample import pick_papers


def test_pick_papers_is_balanced_and_uses_rag_papers_only():
    metadata = pd.DataFrame(
        {
            "category": ["a", "a", "a", "b", "b", "b"],
            "usage": ["rag", "rag", "classification"] * 2,
        }
    )

    picked = pick_papers(metadata, per_category=2)

    assert picked["category"].value_counts().to_dict() == {"a": 2, "b": 2}
    assert set(picked["usage"]) == {"rag"}