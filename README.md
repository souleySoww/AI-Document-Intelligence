# AI Document Intelligence

An intelligent document assistant for arXiv papers, built as an EPITA NLP graded project:
from classical NLP to Large Language Models and Retrieval-Augmented Generation (RAG).

> **Status:** work in progress.

## Roadmap

- [x] Project setup
- [x] Data collection
- [x] Preprocessing, Bag-of-Words, TF-IDF, LDA
- [x] Semantic search
- [x] LSTM vs DistilBERT classification
- [x] RAG pipeline
- [x] Streamlit app
- [x] Evaluation
- [x] Technical report

## Project structure

```
src/docintel/   Reusable Python package
notebooks/      Experiments, one or more per module
data/           Local data (not versioned)
tests/          Unit tests
docs/           Project documentation
```

## Installation

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install -e .
pytest
ollama pull qwen3.5:2b-q4_K_M
vector_store
```
To rebuild the dataset, see [docs/DATASET.md](docs/DATASET.md).

## Compute

Development runs on a CPU laptop with 8 GB of RAM. GPU workloads (fine-tuning,
large-scale embedding) run on Google Colab with a T4 GPU.


## Application

Features: chat with cited and highlighted passages, TF-IDF vs embedding search,
document library, PDF/TXT upload, summaries and classification.

![Application screenshot](docs/images/app.png)


No powerful machine? Use [the Colab notebook](notebooks/03_streamlit_app_colab.ipynb).