from docintel.topics import fit_lda
from docintel.vectorization import build_matrices


def test_lda_separates_two_obvious_themes():
    documents = [["robot", "arm", "grasp"] * 5] * 3
    documents += [["query", "index", "database"] * 5] * 3
    _, bow, _ = build_matrices(documents, min_df=1, max_df=1.0)

    _, doc_topics = fit_lda(bow, n_topics=2)
    labels = doc_topics.argmax(axis=1)

    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]