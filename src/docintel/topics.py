"""Discover the main topics of the corpus with LDA."""

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation

from docintel import config
from docintel.vectorization import build_matrices, load_tokens


def fit_lda(bow, n_topics):
    """Fit LDA and return the model and the document-topic matrix."""
    lda = LatentDirichletAllocation(
        n_components=n_topics, max_iter=50, random_state=config.RANDOM_SEED
    )
    return lda, lda.fit_transform(bow)


def topic_words(lda, terms, n=10):
    """Return the most probable words of each topic."""
    return [
        [str(terms[i]) for i in weights.argsort()[::-1][:n]]
        for weights in lda.components_
    ]


def main():
    ids, documents = load_tokens()
    vectorizer, bow, _ = build_matrices(documents, max_df=0.7)
    lda, doc_topics = fit_lda(bow, n_topics=len(config.CATEGORIES))

    for number, words in enumerate(topic_words(lda, vectorizer.get_feature_names_out())):
        print(f"Topic {number}: {', '.join(words)}")

    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    categories = metadata.set_index("arxiv_id").loc[ids, "category"]
    table = pd.crosstab(
        categories.to_numpy(),
        doc_topics.argmax(axis=1),
        rownames=["category"],
        colnames=["topic"],
    )
    print(table)


if __name__ == "__main__":
    main()