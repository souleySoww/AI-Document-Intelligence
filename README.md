# AI Document Intelligence

[![Tests](https://github.com/souleySoww/AI-Document-Intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/souleySoww/AI-Document-Intelligence/actions/workflows/tests.yml)

A document assistant for arXiv papers: search, classify and ask questions, with the source
passages behind each answer. Built as an EPITA NLP project, from classical NLP to
Retrieval-Augmented Generation (RAG).

![Application screenshot](docs/images/app.png)

## Features
- Chat with cited and highlighted passages; refusal when the answer is not found
- TF-IDF and semantic search, side by side
- PDF/TXT upload, document library and summaries
- Paper classification with a fine-tuned DistilBERT

## Architecture

```mermaid
flowchart LR
    A[arXiv PDFs] --> B[Extraction and cleaning] --> C[Chunking]
    C --> D[MiniLM embeddings] --> E[(FAISS)]
    Q[Question] --> E --> F[Top-k passages] --> G[Qwen3.5 2B] --> H[Answer and sources]
```

## Results

| Experiment | Result |
|---|---|
| Search (MRR, 12 queries) | TF-IDF 0.688, embeddings 0.833 |
| Classification (macro F1, 750 papers) | BiLSTM 0.871, DistilBERT 0.917 |
| RAG (150 words, k=8, 24 answerable questions) | 18 relevant answers |
| RAG hallucination rate (30 questions) | 30% |
| Unanswerable questions refused | 6 of 6 |

RAG judgments were LLM-assisted and the test set is small: see
[docs/EVALUATION.md](docs/EVALUATION.md).

## Quick start

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/souleySoww/AI-Document-Intelligence.git
cd AI-Document-Intelligence
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install -e .
ollama pull qwen3.5:2b-q4_K_M
```

Build the data and models (long on a CPU):

```bash
for step in collection download extraction preprocessing chunking vector_store dataset transformer
do python -m docintel.$step; done
```

Run the app and the tests:

```bash
streamlit run app.py
pytest
```

No GPU? Use [the Colab notebook](notebooks/03_streamlit_app_colab.ipynb).

## Notebooks

| Notebook | Content |
|---|---|
| [01](notebooks/01_classical_nlp.ipynb) | Preprocessing and LDA |
| [02](notebooks/02_classification_colab.ipynb) | LSTM vs DistilBERT |
| [03](notebooks/03_streamlit_app_colab.ipynb) | Run the app on Colab |
| [04](notebooks/04_semantic_search.ipynb) | TF-IDF vs semantic search |
| [05](notebooks/05_rag.ipynb) | RAG and evaluation |

## Project structure

```
src/docintel/   Python package
app.py          Streamlit interface
notebooks/      Experiments
evaluation/     Test sets, judgments and results
docs/           Dataset, evaluation and results notes
tests/          Unit tests
```

## Documentation
[Dataset](docs/DATASET.md) · [Search](docs/SEARCH_RESULTS.md) ·
[Classification](docs/CLASSIFICATION_RESULTS.md) · [Evaluation](docs/EVALUATION.md) ·


## Limitations
Small English corpus, flattened tables, no OCR, no conversation memory. Answers can contain
unsupported claims: check the displayed passages.

## Author
Yahya Sow, EPITA.