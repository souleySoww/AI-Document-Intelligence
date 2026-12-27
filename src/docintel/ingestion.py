"""Add an uploaded PDF or TXT document to the vector store."""

from pathlib import Path

import pymupdf

from docintel.chunking import chunk_pages
from docintel.extraction import clean_text
from docintel.vector_store import embed


def read_pages(name, data):
    """Return the cleaned pages of an uploaded file."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return [clean_text(page.get_text()) for page in document]
    
    if suffix == ".txt":
        return [clean_text(data.decode("utf-8", errors="replace"))]
    raise ValueError("Only PDF or TXT files are supported")


def add_document(store, name, data):
    """Index a document and return its pages. Nothing is written to disk."""
    if any(chunk["arxiv_id"] == name for chunk in store.chunks):
        raise ValueError("f{name} is already indexed")

    pages = read_pages(name, data)
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError(f"No text found in {name}")

    store.index.add(embed(store.model, [c["text"] for c in chunks]))
    store.chunks.extend({"arxiv_id": name} | chunk for chunk in chunks)
    return pages