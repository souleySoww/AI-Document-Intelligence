"""Collect arXiv metadata for the corpus."""

import arxiv
import pandas as pd

from docintel import config

# A fixed end date keeps the selection stable over time
DATE_FILTER = "submittedDate:[202201010000 TO 202611302359]"


def to_record(paper):
    """Convert an arXiv result into a flat dictionary."""
    return {
        "arxiv_id": paper.get_short_id(),
        "title": " ".join(paper.title.split()),
        "abstract": " ".join(paper.summary.split()),
        "category": paper.primary_category,
        "published": paper.published.date().isoformat(),
        "url": paper.entry_id,
        "pdf_url": paper.pdf_url,
    }


def fetch_category(client, category, n_papers):
    """Fetch the most recent papers whose primary category matches."""
    search = arxiv.Search(
        query=f"cat:{category} AND {DATE_FILTER}",
        max_results=None,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    records = []
    for paper in client.results(search):
        if paper.primary_category != category:
            continue
        records.append(to_record(paper))
        if len(records) == n_papers:
            break
    return records


def assign_usage(records, n_pdfs):
    """Reserve the first papers for RAG, the others for classification."""
    for index, record in enumerate(records):
        record["usage"] = "rag" if index < n_pdfs else "classification"
    return records


def main():
    client = arxiv.Client(page_size=200, delay_seconds=3.0, num_retries=5)
    n_papers = config.PDFS_PER_CATEGORY + config.ABSTRACTS_PER_CATEGORY
    corpus = []

    for category in config.CATEGORIES:
        print(f"Fetching {category}...")
        records = fetch_category(client, category, n_papers)
        print(f"  {len(records)}/{n_papers} papers")
        corpus.extend(assign_usage(records, config.PDFS_PER_CATEGORY))

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(corpus).to_csv(config.RAW_DIR / "metadata.csv", index=False)
    print(f"Saved {len(corpus)} records")


if __name__ == "__main__":
    main()