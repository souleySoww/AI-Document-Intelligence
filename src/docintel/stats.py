"""Compute statistics about the PDF corpus."""

import pandas as pd
import pymupdf

from docintel import config


def pdf_stats(path):
    """Return the number of pages and words of a PDF."""
    with pymupdf.open(path) as document:
        n_words = sum(len(page.get_text().split()) for page in document)
        return {"n_pages": document.page_count, "n_words": n_words}


def main():
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    papers = metadata[metadata["usage"] == "rag"]

    rows = []
    for paper in papers.itertuples():
        path = config.RAW_DIR / "pdfs" / f"{paper.arxiv_id}.pdf"
        row = {"arxiv_id": paper.arxiv_id, "category": paper.category}
        rows.append(row | pdf_stats(path))

    stats = pd.DataFrame(rows)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stats.to_csv(config.PROCESSED_DIR / "corpus_stats.csv", index=False)

    columns = ["n_pages", "n_words"]
    print(f"Documents: {len(stats)}")
    print(stats[columns].describe().round(0))
    print(stats.groupby("category")[columns].mean().round(0))


if __name__ == "__main__":
    main()