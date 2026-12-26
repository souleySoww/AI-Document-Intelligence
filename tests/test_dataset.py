import pandas as pd

from docintel.dataset import split_data


def test_split_is_stratified_and_disjoint():
    data = pd.DataFrame({"arxiv_id": range(100), "label": [i % 5 for i in range(100)]})

    parts = split_data(data)

    assert [len(p) for p in parts.values()] == [70, 15, 15]
    assert set(parts["test"]["label"].value_counts()) == {3}
    ids = [i for p in parts.values() for i in p["arxiv_id"]]
    assert len(ids) == len(set(ids))