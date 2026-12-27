from docintel.evaluate import retrieval_metrics


def test_retrieval_metrics():
    results = [
        {"arxiv_id": "a", "page": 1},
        {"arxiv_id": "a", "page": 2},
        {"arxiv_id": "b", "page": 1},
        {"arxiv_id": "c", "page": 1},
    ]

    assert retrieval_metrics(results, "a", 1) == {
        "page_recall": 1.0,
        "page_precision": 0.25,
        "paper_precision": 0.5,
    }