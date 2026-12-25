# TF-IDF vs semantic search

Corpus: title and abstract of 80 papers. 12 queries (5 keyword, 7 paraphrase).

| Method | P@5 (max 0.400) | MRR | Keyword P@5 | Paraphrase P@5 |
|---|---|---|---|---|
| TF-IDF | 0.200 | 0.688 | 0.280 | 0.143 |
| Embeddings | 0.367 | 0.833 | 0.320 | 0.400 |

## Analysis
- TF-IDF only matches shared words, so it struggles when a query is rephrased.
- Embeddings capture meaning and find 22 of the 24 relevant results (TF-IDF: 12).
- Keyword search remains useful for exact names, acronyms and identifiers,
  and its matches are easy to explain.

## Concepts
- A word embedding represents one word; a document embedding represents a whole text.
- Two similar sentences with no common word have a TF-IDF cosine similarity of zero.
- Contextual embeddings give a word a different vector depending on its sentence.

## Limitations
- Relevance judgments were produced with an LLM (Claude), which also proposed the queries.
- Pooled evaluation: papers found by neither method were not judged.
- Small test set; the results are indicative only.
- The embedding model truncates long texts.