# Dataset description

## Source and collection

Scientific papers from [arXiv](https://arxiv.org), collected through the arXiv API.
For each category, we take the most recently submitted papers (submission date up to
30 November 2026) whose **primary** category matches.
The collected papers were submitted between 11 March and 30 November 2026.

## Content

Language: English.

| Category | Topic | PDFs (RAG) | Abstracts (classification) |
|---|---|---|---|
| cs.CL | Natural Language Processing | 16 | 1,000 |
| cs.CV | Computer Vision | 16 | 1,000 |
| cs.RO | Robotics | 16 | 1,000 |
| cs.CR | Cryptography and Security | 16 | 1,000 |
| cs.DB | Databases | 16 | 1,000 |
| **Total** | | **80** | **5,000** |

The two sets are disjoint, to avoid data leakage.

## Statistics

| | PDF documents | Abstracts |
|---|---|---|
| Format | PDF | Text (CSV) |
| Count | 80 | 5,000 |
| Mean length (words) | 12,980 | XXX |
| Median length (words) | 11,044 | |

PDFs have 23 pages on average (median 18, from 4 to 221), about 1.04 million words in total.
Word counts are whitespace-based and include references, tables and formulas.

## Reproduction

```bash
python -m docintel.collection
python -m docintel.download
python -m docintel.stats
```

## Usage rights

Papers are downloaded for academic use only and are **not redistributed** in this repository.
Each paper keeps the licence chosen by its authors, shown on its arXiv page.
See the [arXiv API terms of use](https://info.arxiv.org/help/api/tou.html).

## Limitations

- Only recent papers, so the corpus is not representative of each field over time.
- One label per paper, although many papers span several categories.
- One document has 221 pages and may be over-represented in retrieval.
- arXiv metadata and PDF versions can change, so a later run may differ slightly.