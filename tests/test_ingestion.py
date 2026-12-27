import faiss
import numpy as np
import pytest

from docintel.ingestion import add_document
from docintel.vector_store import VectorStore


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for _ in texts])


def test_uploaded_text_becomes_searchable():
    store = VectorStore([], faiss.IndexFlatIP(2), FakeModel())

    add_document(store, "notes.txt", b"Robots can walk.")

    assert store.search("robot", k=1)[0]["arxiv_id"] == "notes.txt"
    with pytest.raises(ValueError):
        add_document(store, "notes.txt", b"Robots can walk.")


def test_unsupported_format_is_rejected():
    store = VectorStore([], faiss.IndexFlatIP(2), FakeModel())

    with pytest.raises(ValueError):
        add_document(store, "photo.png", b"data")