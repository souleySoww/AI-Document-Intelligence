"""Helpers of the Streamlit interface."""

import html
import re

from spacy.lang.en.stop_words import STOP_WORDS


def highlight(text, question):
    """Return safe HTML where the words of the question are marked."""
    words = set(re.findall(r"\w{3,}", question.lower())) - STOP_WORDS
    if not words:
        return html.escape(text)

    pattern = r"\b(" + "|".join(map(re.escape, words)) + r")\b"
    parts = re.split(pattern, text, flags=re.IGNORECASE)
    # Odd positions hold the matched words; every part is escaped
    return "".join(
        f"<mark>{html.escape(part)}</mark>" if i % 2 else html.escape(part)
        for i, part in enumerate(parts)
    )


class FilteredStore:
    """Restrict a vector store to a selection of documents."""

    def __init__(self, store, documents):
        self.store = store
        self.documents = set(documents)

    def search(self, query, k=5):
        if not self.documents:
            return self.store.search(query, k)
        results = self.store.search(query, self.store.index.ntotal)
        return [r for r in results if r["arxiv_id"] in self.documents][:k]