"""Build Bag-of-Words and TF-IDF representations of the corpus."""

import json

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from docintel import config

INPUT_PATH = config.PROCESSED_DIR / "tokens.jsonl"


def identity(tokens):
    """The documents are already tokenized."""
    return tokens


def load_tokens():
    """Return the document ids and their token lists."""
    with INPUT_PATH.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    ids = [record["arxiv_id"] for record in records]
    return ids, [record["tokens"] for record in records]


def build_matrices(documents, min_df=2, max_df=0.9):
    """Return the vectorizer, the BoW matrix and the TF-IDF matrix."""
    vectorizer = CountVectorizer(analyzer=identity, min_df=min_df, max_df=max_df)
    bow = vectorizer.fit_transform(documents)
    tfidf = TfidfTransformer().fit_transform(bow)
    return vectorizer, bow, tfidf


def top_terms(matrix, terms, row, n=8):
    """Return the n highest weighted terms of one document."""
    weights = matrix[row].toarray().ravel()
    return [str(terms[i]) for i in weights.argsort()[::-1][:n]]


def main():
    ids, documents = load_tokens()
    vectorizer, bow, tfidf = build_matrices(documents)
    terms = vectorizer.get_feature_names_out()

    print(f"Matrix shape: {bow.shape}")
    print(f"Non-zero cells: {bow.nnz / (bow.shape[0] * bow.shape[1]):.1%}")
    for row in range(3):
        print(f"\n{ids[row]}")
        print("  BoW   :", top_terms(bow, terms, row))
        print("  TF-IDF:", top_terms(tfidf, terms, row))


if __name__ == "__main__":
    main()