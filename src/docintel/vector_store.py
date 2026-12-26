"""Embed the chunks and search them with FAISS."""

import json

import faiss
from sentence_transformers import SentenceTransformer

from docintel import config
from docintel.chunking import CHUNKS_PATH
from docintel.search import MODEL_NAME

INDEX_PATH = config.PROCESSED_DIR / "chunks.faiss"

def load_chunks(path=CHUNKS_PATH):
    with path.open(encoding="utf-8") as source :
        return [json.loads(line) for line in source]



def embed(model, texts, show_progress=False):
    """Return normalized embeddings, one row per text."""
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=show_progress
        ).astype("float32")



def build_index(vectors):
    """Exact inner-product index, equal to cosine similarity here."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index



class VectorStore:
    def __init__(self, chunks, index, model):
        self.chunks = chunks
        self.index = index
        self.model = model


    def search(self, query, k=5):
        """Return the k closest chunks with their scores."""
        scores, ids = self.index.search(embed(self.model, [query]), k)
        return [
            self.chunks[i] | {"score": float(score)}
            for score, i in zip(scores[0], ids[0])
            if i != -1 
        ]


    @classmethod
    def load(cls):
        index = faiss.read_index(str(INDEX_PATH))
        return cls(load_chunks(), index, SentenceTransformer(MODEL_NAME))


def main():
    chunks = load_chunks()
    model = SentenceTransformer(MODEL_NAME)
    vectors = embed(model, [c["text"] for c in chunks], show_progress=True)
    faiss.write_index(build_index(vectors), str(INDEX_PATH))
    print(f"Indexed {len(chunks)} chunks of dimension {vectors.shape[1]}")



if __name__ == "__main__":
    main()