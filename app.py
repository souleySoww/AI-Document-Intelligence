"""Streamlit interface of the document assistant."""

import pandas as pd
import streamlit as st

from docintel import config
from docintel.classifier import Classifier
from docintel.ingestion import add_document
from docintel.rag import NO_ANSWER, answer
from docintel.vector_store import VectorStore


@st.cache_resource
def load_store():
    return VectorStore.load()


@st.cache_resource
def load_classifier():
    return Classifier.load()


@st.cache_resource
def uploaded_categories():
    """Category of each uploaded document, shared like the store."""
    return {}



@st.cache_data
def load_titles():
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    return dict(zip(metadata["arxiv_id"], metadata["title"]))


def handle_uploads(files, store):
    categories = uploaded_categories()
    for file in files:
        if file.name in categories:
            continue
        try:
            classifier = load_classifier()
            pages = add_document(store, file.name, file.getvalue())
            categories[file.name] = classifier.predict(" ".join(pages)[:3000])
        except (ValueError, RuntimeError, OSError) as error:
            st.error(f"{file.name}: {error}")


def show_sources(sources):
    titles = load_titles()
    st.subheader("Retrieved passages")
    for number, source in enumerate(sources, start=1):
        name = titles.get(source["arxiv_id"], source["arxiv_id"])
        label = f"[{number}] {name}, page {source['page']} ({source['score']:.2f})"
        with st.expander(label):
            if source["arxiv_id"] in titles:
                st.markdown(f"https://arxiv.org/abs/{source['arxiv_id']}")
            # Plain text: document content must not be rendered as Markdown
            st.text(source["text"])



def main():
    st.title("AI Document Intelligence")
    store = load_store()

    with st.sidebar:
        st.header("Add documents")
        files = st.file_uploader(
            "PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True
        )
        handle_uploads(files, store)
        for name, (category, probability) in uploaded_categories().items():
            st.success(f"{name}: {category} ({probability:.0%})")

    question = st.text_input("Ask a question the documents")
    if st.button("Ask") and question.strip():
        try:
            with st.spinner("Searching and generating..."):
                result = answer(question, store)
        
        except OSError:
            st.error("The language model did not respond. Check that Ollama is running.")
            return 
        
        if result["answer"] == NO_ANSWER:
            st.warning(NO_ANSWER)
        
        else:
            st.markdown(result(["answer"]))
            show_sources(result["sources"])
        
        st.caption(f"Response time: {result["seconds"]:.1f} s")


if __name__ == "__main__":
    main()