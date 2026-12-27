"""Export sample pages of some papers, to write evaluation questions."""

import json

import pandas as pd

from docintel import config
from docintel.extraction import OUTPUT_PATH as DOCUMENTS_PATH

SAMPLE_PATH = config.PROCESSED_DIR / "question_material.md"
PAPERS_PER_CATEGORY = 4


def pick_papers(metadata, per_category, seed=config.RANDOM_SEED):
    """Pick the same number of RAG papers in every category."""
    papers = metadata[metadata["usage"] == "rag"]
    return papers.groupby("category").sample(per_category, random_state=seed)


def main():
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    with DOCUMENTS_PATH.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source]
    pages = {d["arxiv_id"]: d["pages"] for d in documents}

    blocks = []
    for paper in pick_papers(metadata, PAPERS_PER_CATEGORY).itertuples():
        blocks.append(f"# {paper.arxiv_id} ({paper.category}) {paper.title}")
        # The first page and one page from the middle of the paper
        for index in sorted({0, len(pages[paper.arxiv_id]) // 2}):
            text = pages[paper.arxiv_id][index][:2500]
            blocks.append(f"## page {index + 1}\n{text}")

    SAMPLE_PATH.write_text("\n\n".join(blocks), encoding="utf-8")
    print(f"Written to {SAMPLE_PATH}")


if __name__ == "__main__":
    main()