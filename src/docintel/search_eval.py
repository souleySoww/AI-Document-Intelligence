"""Compare TF-IDF and embedding search on a set of queries."""

import sys

import pandas as pd

from docintel import config
from docintel.search import EmbeddingSearch, TfidfSearch, load_papers

EVAL_DIR = config.PROJECT_ROOT / "evaluation"
QUERIES_PATH = EVAL_DIR / "queries.csv"
JUDGMENTS_PATH = EVAL_DIR / "judgments.csv"
K = 5


def precision_at_k(ranked_ids, relevant_ids, k=K):
    """Share of the top k results that are relevant."""
    return sum(i in relevant_ids for i in ranked_ids[:k]) / k


def reciprocal_rank(ranked_ids, relevant_ids):
    """Inverse of the rank of the first relevant result."""
    for rank, arxiv_id in enumerate(ranked_ids, start=1):
        if arxiv_id in relevant_ids:
            return 1 / rank
    return 0.0


def run_engines(papers, queries):
    """Return the top k ids of every method for every query."""
    engines = {
        "tfidf": TfidfSearch(papers["text"]),
        "embeddings": EmbeddingSearch(papers["text"]),
    }
    rows = []
    for query in queries.itertuples():
        for method, engine in engines.items():
            ids = [papers.loc[i, "arxiv_id"] for i, _ in engine.search(query.query, K)]
            rows.append(
                {"query_id": query.query_id, "type": query.type,
                 "method": method, "ids": ids}
            )
    return pd.DataFrame(rows)


def build_pool(runs, papers, queries):
    """Write the results to judge, without saying which method found them."""
    if JUDGMENTS_PATH.exists():
        sys.exit("judgments.csv already exists: delete it to start again")

    pool = runs.explode("ids")[["query_id", "ids"]].drop_duplicates()
    pool = pool.rename(columns={"ids": "arxiv_id"})
    pool = pool.merge(queries[["query_id", "query"]], on="query_id")
    pool = pool.merge(papers[["arxiv_id", "title", "abstract"]], on="arxiv_id")
    pool["relevant"] = ""
    pool.sort_values(["query_id", "arxiv_id"]).to_csv(JUDGMENTS_PATH, index=False)
    print(f"{len(pool)} results to judge in {JUDGMENTS_PATH.name}")


def score(runs):
    """Print the metrics of each method."""
    judgments = pd.read_csv(JUDGMENTS_PATH, dtype={"arxiv_id": str})
    if not judgments["relevant"].isin([0, 1]).all():
        sys.exit("Every row needs 0 or 1 in the 'relevant' column")

    relevant = judgments[judgments["relevant"] == 1]
    relevant = relevant.groupby("query_id")["arxiv_id"].apply(set).to_dict()

    for metric in (precision_at_k, reciprocal_rank):
        runs[metric.__name__] = [
            metric(run.ids, relevant.get(run.query_id, set()))
            for run in runs.itertuples()
        ]

    columns = ["precision_at_k", "reciprocal_rank"]
    print(runs.groupby("method")[columns].mean().round(3))
    print(runs.groupby(["type", "method"])[columns].mean().round(3))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("pool", "score"):
        sys.exit("Usage: python -m docintel.search_eval pool|score")

    papers = load_papers()
    queries = pd.read_csv(QUERIES_PATH)
    runs = run_engines(papers, queries)

    if command == "pool":
        build_pool(runs, papers, queries)
    else:
        score(runs)


if __name__ == "__main__":
    main()