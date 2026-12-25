"""Search the corpus with TF-IDF or pre-trained embeddings."""

import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from docintel import config
from docintel.preprocessing import load_nlp, preprocess
from docintel.vectorization import identity

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_papers():
    """Return the RAG papers with the text to search."""
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    papers = metadata[metadata["usage"] == "rag"].reset_index(drop=True)
    papers["text"] = papers["title"] + ". " + papers["abstract"]
    return papers


def top_k(scores, k):
    """Return (index, score) pairs, best first."""
    order = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in order]


class TfidfSearch:
    def __init__(self, texts):
        self.nlp = load_nlp()
        self.vectorizer = TfidfVectorizer(analyzer=identity)
        self.matrix = self.vectorizer.fit_transform(preprocess(self.nlp, texts))

    def search(self, query, k=5):
        vector = self.vectorizer.transform(preprocess(self.nlp, [query]))
        # Rows are L2-normalized, so the dot product is the cosine similarity
        return top_k((self.matrix @ vector.T).toarray().ravel(), k)


class EmbeddingSearch:
    def __init__(self, texts, model=None):
        self.model = model or SentenceTransformer(MODEL_NAME)
        self.matrix = self.model.encode(list(texts), normalize_embeddings=True)

    def search(self, query, k=5):
        vector = self.model.encode([query], normalize_embeddings=True)[0]
        return top_k(self.matrix @ vector, k)


def main():
    query = " ".join(sys.argv[1:])
    if not query:
        sys.exit('Usage: python -m docintel.search "your query"')

    papers = load_papers()
    engines = {"TF-IDF": TfidfSearch, "Embeddings": EmbeddingSearch}

    for name, engine in engines.items():
        print(f"\n{name}")
        for index, score in engine(papers["text"]).search(query):
            paper = papers.loc[index]
            print(f"  {score:.3f} [{paper.category}] {paper.title[:80]}")


if __name__ == "__main__":
    main()