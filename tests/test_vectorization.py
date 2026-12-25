from docintel.vectorization import build_matrices, top_terms


def test_tfidf_favours_rare_terms():
    documents = [
        ["model", "model", "robot", "robot"],
        ["model", "query"],
        ["model", "image"],
    ]

    vectorizer, bow, tfidf = build_matrices(documents, min_df=1, max_df=1.0)
    terms = vectorizer.get_feature_names_out()

    assert bow.shape == (3, 4)
    assert top_terms(tfidf, terms, row=0, n=1) == ["robot"]