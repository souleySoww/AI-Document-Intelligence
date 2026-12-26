import numpy as np

from docintel.vector_store import VectorStore, build_index, embed


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] if "robot" in t else [0.0, 1.0] for t in texts])


def test_search_returns_closest_chunk_first():
    chunks = [{"text": "a database"}, {"text": "a robot"}]
    model = FakeModel()
    index = build_index(embed(model, [c["text"] for c in chunks]))

    results = VectorStore(chunks, index, model).search("robot", k=5)

    assert [r["text"] for r in results] == ["a robot", "a database"]
    assert results[0]["score"] == 1.0