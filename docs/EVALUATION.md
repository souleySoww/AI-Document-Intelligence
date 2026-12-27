# RAG evaluation

## Method
30 questions (`evaluation/questions.csv`): 24 answerable, 6 not answerable from the corpus.
Generator: Qwen3.5 2B (Ollama) on a Colab T4, temperature 0, minimum similarity 0.3.

- Retrieval, automatic: a passage is correct if it comes from the expected paper and page.
  Precision is also reported at paper level.
- Answers, judged for three configurations (`evaluation/rag_judgments.csv`):
  - relevance: the answer gives what was asked (or correctly refuses);
  - faithfulness: every claim is supported by the retrieved context;
  - hallucination rate: share of all answers with at least one unsupported claim.

## Retrieval and response time

| Chunk size | k | Page recall | Page precision | Paper precision | Mean time (s) |
|---|---|---|---|---|---|
| 100 | 3 | 0.458 | 0.194 | 0.944 | 1.05 |
| 100 | 5 | 0.625 | 0.183 | 0.917 | 1.18 |
| 100 | 8 | 0.750 | 0.146 | 0.906 | 1.27 |
| 150 | 3 | 0.375 | 0.139 | 0.917 | 1.31 |
| 150 | 5 | 0.375 | 0.108 | 0.858 | 1.24 |
| 150 | 8 | 0.583 | 0.120 | 0.823 | 1.29 |
| 200 | 3 | 0.292 | 0.125 | 0.903 | 1.18 |
| 200 | 5 | 0.375 | 0.092 | 0.892 | 1.27 |
| 200 | 8 | 0.625 | 0.109 | 0.859 | 1.37 |

## Answer quality

| Configuration | Relevant (of 24) | Faithful (of written answers) | Hallucination rate | False refusals |
|---|---|---|---|---|
| 150 / 5 | 14 | 10/22 | 40% | 2 |
| 150 / 8 | 18 | 14/23 | 30% | 1 |
| 100 / 8 | 14 | 13/21 | 27% | 3 |

## Absent answers
All 6 unanswerable questions were refused in the three judged configurations.
Some refusals used different wording from the required sentence, so the automatic
exact-match rate (4/6 to 6/6) underestimates them.

## Analysis
- A larger k improves page recall but tends to lower precision.
- We chose 150 words and k=8: most relevant answers and fewest false refusals.
  100/8 retrieves the right page more often and hallucinates slightly less.
- Better retrieval does not guarantee a correct answer: the 2B model reads the wrong
  table column, confuses method variants or adds unsupported details.

## Limitations
- Questions and judgments were produced with an LLM (Claude); only a sample was checked
  by the author.
- Judgments compared each claim with the closest passages, not a full reading of each context.
- Small test set, mostly first-page questions that name the method.
- The configuration was chosen on the same questions used to measure it.
- Page-level ground truth ignores other pages holding the same information.

## Possible improvements
A larger language model, a reranker, table-aware extraction and a separate test set.