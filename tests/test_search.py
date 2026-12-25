import numpy as np

from docintel.search import EmbeddingSearch, top_k


class FakeModel:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0] if "robot" in t else [0.0, 1.0] for t in texts])


def test_top_k_returns_best_scores_first():
    assert top_k(np.array([0.1, 0.9, 0.5]), k=2) == [(1, 0.9), (2, 0.5)]


def test_embedding_search_ranks_closest_text_first():
    engine = EmbeddingSearch(["a database", "a robot"], model=FakeModel())

    assert engine.search("robot arm", k=1)[0][0] == 1