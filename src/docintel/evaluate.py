"""Evaluate the RAG pipeline with several chunk sizes and values of k."""

import json
import sys

import pandas as pd
from sentence_transformers import SentenceTransformer

from docintel import config
from docintel.chunking import chunk_pages, is_bibliography
from docintel.extraction import OUTPUT_PATH as DOCUMENTS_PATH
from docintel.llm import generate
from docintel.rag import NO_ANSWER, answer
from docintel.search import MODEL_NAME
from docintel.vector_store import VectorStore, build_index, embed

EVAL_DIR = config.PROJECT_ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "rag"
CHUNK_SETTINGS = [(100, 20), (150, 30), (200, 40)]
K_VALUES = [3, 5, 8]


def retrieval_metrics(results, arxiv_id, page):
    """Score retrieved chunks against the expected paper and page."""
    on_page = [r["arxiv_id"] == arxiv_id and r["page"] == page for r in results]
    in_paper = [r["arxiv_id"] == arxiv_id for r in results]
    return {
        "page_recall": float(any(on_page)),
        "page_precision": sum(on_page) / len(results),
        "paper_precision": sum(in_paper) / len(results),
    }


def make_store(documents, size, overlap, model):
    """Build an in-memory index for one chunking configuration."""
    chunks = [
        {"arxiv_id": d["arxiv_id"]} | chunk
        for d in documents
        for chunk in chunk_pages(d["pages"], size, overlap)
        if not is_bibliography(chunk["text"])
    ]
    vectors = embed(model, [c["text"] for c in chunks], show_progress=True)
    return VectorStore(chunks, build_index(vectors), model)


def run(store, questions, k):
    """Answer every question and collect the measures."""
    rows = []
    for q in questions.itertuples():
        retrieved = store.search(q.question, k)
        result = answer(q.question, store, k=k)
        row = {
            "question_id": q.question_id,
            "answerable": q.answerable,
            "question": q.question,
            "expected_answer": q.expected_answer,
            "answer": result["answer"],
            "refused": float(result["answer"] == NO_ANSWER),
            "seconds": result["seconds"],
        }
        if q.answerable:
            row |= retrieval_metrics(retrieved, q.arxiv_id, int(q.page))
        row["context"] = "\n\n".join(
            f"[{n}] {p['text']}" for n, p in enumerate(result["sources"], 1)
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows):
    """Aggregate the measures of one configuration."""
    known = rows[rows["answerable"] == 1]
    unknown = rows[rows["answerable"] == 0]
    return {
        "page_recall": known["page_recall"].mean(),
        "page_precision": known["page_precision"].mean(),
        "paper_precision": known["paper_precision"].mean(),
        "false_refusal_rate": known["refused"].mean(),
        "correct_refusal_rate": unknown["refused"].mean(),
        "mean_seconds": rows["seconds"].mean(),
    }


def main():
    if (RESULTS_DIR / "summary.csv").exists():
        sys.exit("Results already exist: move evaluation/rag before running again")

    questions = pd.read_csv(EVAL_DIR / "questions.csv", dtype={"arxiv_id": str})
    with DOCUMENTS_PATH.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    model = SentenceTransformer(MODEL_NAME)
    generate("Reply with OK.", "OK")  # load the model before timing
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for size, overlap in CHUNK_SETTINGS:
        store = make_store(documents, size, overlap, model)
        for k in K_VALUES:
            print(f"chunk size {size}, k = {k}")
            rows = run(store, questions, k)
            rows.to_csv(RESULTS_DIR / f"answers_{size}_{k}.csv", index=False)
            setting = {"chunk_size": size, "k": k, "chunks": len(store.chunks)}
            summary.append(setting | summarize(rows))

    table = pd.DataFrame(summary).round(3)
    table.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()