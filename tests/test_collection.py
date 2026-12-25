from docintel.collection import assign_usage


def test_first_papers_are_reserved_for_rag():
    records = [{"arxiv_id": str(i)} for i in range(5)]

    result = assign_usage(records, n_pdfs=2)

    usages = [record["usage"] for record in result]
    assert usages == ["rag", "rag", "classification", "classification", "classification"]