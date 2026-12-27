# AI Document Intelligence: Technical Report

Yahya \[Sow\] · EPITA, Natural Language Processing · \[4th jan 2027\]

Repository: https://github.com/souleySoww/AI-Document-Intelligence

## 1. Introduction and problem statement

Organizations and researchers accumulate more text than they can read. Keyword search finds documents that share words with a query, but it misses documents that express the same idea differently, and it returns documents rather than answers. A language model can answer in natural language, but on its own it answers from its training data and may invent facts.

This project builds a document assistant for research papers that addresses both problems. A user can upload documents, search them by keywords or by meaning, classify them, ask questions and check the passages behind each answer. When the collection does not contain the answer, the system should say so.

The work follows four stages of increasing complexity: classical NLP (preprocessing, Bag-of-Words, TF-IDF, topic modeling), embeddings and semantic search, Transformer classification compared with an LSTM, and Retrieval-Augmented Generation (RAG). Each stage is evaluated, and the errors observed are discussed in this report.

## 2. Dataset description

### 2.1 Source and collection

The papers come from arXiv and were collected through its API. Five categories with distinct topics were chosen: Natural Language Processing (cs.CL), Computer Vision (cs.CV), Robotics (cs.RO), Cryptography and Security (cs.CR) and Databases (cs.DB). For each category we took the most recent submissions whose primary category matches, with a submission date up to 30 November 2026. The collected papers were submitted between 11 March and 30 November 2026.

Two disjoint sets were built to avoid data leakage:

| Set | Content | Per category | Total | Used for |
| --- | --- | --- | --- | --- |
| Full papers | PDF | 16 | 80 | Topics, search, RAG |
| Abstracts | Title and abstract | 1,000 | 5,000 | Classification |

### 2.2 Statistics

All documents are in English. The 80 PDFs total about 1,840 pages and 1.04 million words. A paper has 23 pages on average, with a median of 18 pages and 11,044 words, and lengths range from 4 to 221 pages. The mean number of words per paper is 12,980. Word counts are based on whitespace and include references, tables and formulas. Mean abstract length: \[value in words\].

### 2.3 Usage rights

Papers are downloaded for academic use and are not redistributed in the repository. Each paper keeps the licence chosen by its authors. Only public research papers were processed, and generation runs on a local open model, so no document is sent to an external LLM API.

## 3. Approach and algorithms

### 3.1 Architecture

The code is a Python package (`docintel`) with one module per task, unit tests run by GitHub Actions, notebooks for the experiments and a Streamlit application.

```
arXiv -> PDF extraction and cleaning -> chunking -> embeddings -> FAISS index
                                                                     |
Question -> embedding -> top-k passages above a threshold -> LLM -> answer + sources
```

### 3.2 Text preprocessing and classical representations

Text is extracted page by page with PyMuPDF, so that every passage keeps its page number. Cleaning normalizes Unicode (ligatures such as “fi” become two letters), joins words hyphenated at line breaks, removes lines containing only a number and collapses whitespace.

spaCy (`en_core_web_sm`) performs tokenization and lemmatization. Only alphabetic tokens of at least two characters are kept, without general stop words or domain stop words such as *et*, *al*, *fig*, *arxiv*, *url* and *doi*. We chose lemmatization after comparing it with Porter stemming (section 4.1).

Bag-of-Words counts each term in each document. TF-IDF weights these counts by the rarity of the term, with idf = ln((1 + N) / (1 + df)) + 1 in scikit-learn, then normalizes each vector. Terms present in a single document or in more than 90% of them are removed.

Latent Dirichlet Allocation (LDA) models each document as a mixture of topics and each topic as a distribution over words. It is fitted on raw counts, with five topics, 50 iterations and terms present in more than 70% of documents removed.

### 3.3 Semantic search

Both search engines index the title and abstract of the 80 papers. The first uses TF-IDF vectors on lemmas. The second encodes text with `all-MiniLM-L6-v2` into 384-dimensional sentence embeddings. Both rank documents by cosine similarity, so the comparison only changes the representation.

### 3.4 Classification: BiLSTM and DistilBERT

The task is to predict the arXiv category from the title and abstract. The 5,000 abstracts are split, with stratification, into 3,500 for training, 750 for validation and 750 for testing. The model with the best validation macro F1 is evaluated once on the test set.

| Setting | BiLSTM | DistilBERT |
| --- | --- | --- |
| Input | Word ids, vocabulary of at most 20,000 | WordPiece tokens |
| Maximum length | 256 words | 256 tokens |
| Model | 100-d embeddings, 128 hidden units per direction, max pooling, dropout 0.3 | `distilbert-base-uncased` with a new 5-class head |
| Optimizer | Adam, 1e-3 | AdamW, 2e-5, linear schedule with 10% warmup |
| Batch and epochs | 64, 10 epochs | 32, 3 epochs |

The LSTM learns its word embeddings from scratch. DistilBERT starts from weights pre-trained on a large corpus, and all its layers are fine-tuned.

### 3.5 Retrieval-Augmented Generation

- **Chunking.** Each page is split into windows of 150 words with 30 words of overlap. A heuristic removes bibliography chunks, detected by many publication years together with venue names. It reduced the index from 8,942 to 8,106 chunks.
- **Vector store.** Chunk embeddings from MiniLM are stored in an exact FAISS inner-product index, equivalent to cosine similarity on normalized vectors.
- **Retrieval.** The k closest chunks are kept if their score is at least 0.3. The default k is 8.
- **Generation.** Qwen3.5 2B (quantized) runs locally through Ollama, with temperature 0, a 4,096-token context and reasoning mode disabled.
- **Grounding.** The prompt requires the model to use only the numbered passages, to cite them, to ignore instructions written inside them and to reply with a fixed sentence when they do not contain the answer.

Refusal has two levels: if no passage passes the threshold, the model is not called; otherwise the model itself must refuse.

### 3.6 Application

The Streamlit interface offers a chat with cited and highlighted passages, a side-by-side comparison of both search engines, a document library, summaries and classification with the fine-tuned DistilBERT. Uploaded PDF and TXT files are cleaned, chunked and added to the index in memory. A Colab notebook runs the application on a T4 GPU.

![Application screenshot](docs/images/app.png)

## 4. Experimental results

### 4.1 Classical NLP

Before the last artifact filter, the corpus contained 540,947 tokens and 29,666 distinct lemmas. Frequency filtering reduced the vocabulary to 11,234 terms, and only 10.9% of the document-term matrix was non-zero.

On the abstracts of the 80 papers, 3,554 distinct word forms were reduced to 2,287 stems (-36%) or 2,691 lemmas (-24%). Stemming merges more forms but produces non-words such as *cach*, *memori* and *spars*.

TF-IDF promotes terms that are specific to a paper. For a paper on learned indexes, it ranks *planet*, *bulk* and *throughput* among its top terms, while the generic word *dataset* appears only in the raw-count list.

| LDA topic | Main words | Dominant category |
| --- | --- | --- |
| 0 | query, search, graph, vector, retrieval | Databases (9 of 16), Vision (6) |
| 1 | answer, prompt, token, llm, text | NLP (12 of 16) |
| 2 | record, query, user, attack, privacy | Security (10 of 16) |
| 3 | read, write, label, image, agent | No clear category |
| 4 | policy, object, motion, robot, action | Robotics (15 of 16) |

After matching topics to categories one to one, the agreement ranges from 53.8% to 62.5% over five random seeds, with a mean of 59%.

![Application screenshot](docs/images/lda.png)


### 4.2 TF-IDF versus semantic search

Twelve queries were used, five with keywords and seven paraphrased. The top five results of both methods were pooled and judged without the method name.

| Method | Precision@5 (maximum 0.400) | MRR | Keyword P@5 | Paraphrase P@5 |
| --- | --- | --- | --- | --- |
| TF-IDF | 0.200 | 0.688 | 0.280 | 0.143 |
| Embeddings | 0.367 | 0.833 | 0.320 | 0.400 |

Embeddings found 22 of the 24 relevant results, against 12 for TF-IDF. For example, for “how to stop machines from leaking personal information”, embeddings ranked a paper on language models leaking secrets first, while TF-IDF ranked a paper on detecting generated text first.

### 4.3 LSTM versus Transformer

Both models were trained on a Colab T4 GPU.

| Model | Accuracy | Macro F1 | Training time |
| --- | --- | --- | --- |
| BiLSTM | 0.871 | 0.871 | 21 s |
| DistilBERT | 0.917 | 0.917 | 265 s |

| F1 per class | cs.CL | cs.CV | cs.RO | cs.CR | cs.DB |
| --- | --- | --- | --- | --- | --- |
| BiLSTM | 0.827 | 0.860 | 0.925 | 0.853 | 0.890 |
| DistilBERT | 0.910 | 0.901 | 0.925 | 0.920 | 0.931 |

DistilBERT makes 62 errors on 750 test papers against 97 for the LSTM. The LSTM over-predicts cs.CL (precision 0.796, against 0.949 for DistilBERT). DistilBERT’s main confusion is between Vision and Robotics (20 errors), two fields that share many visual perception topics. The cost is a training time about 13 times longer.

![Application screenshot](docs/images/lstm.png)
![Application screenshot](docs/images/bert.png)


### 4.4 RAG evaluation

The test set has 30 questions: 24 with an expected answer, paper and page, and 6 whose answer is absent from the collection. Retrieval is measured automatically. A passage is correct when it comes from the expected paper and page (page precision and recall); paper precision only requires the right paper.

| Chunk size (words) | k | Page recall | Page precision | Paper precision | Mean time (s) |
| --- | --- | --- | --- | --- | --- |
| 100 | 3 | 0.458 | 0.194 | 0.944 | 1.05 |
| 100 | 5 | 0.625 | 0.183 | 0.917 | 1.18 |
| 100 | 8 | 0.750 | 0.146 | 0.906 | 1.27 |
| 150 | 3 | 0.375 | 0.139 | 0.917 | 1.31 |
| 150 | 5 | 0.375 | 0.108 | 0.858 | 1.24 |
| 150 | 8 | 0.583 | 0.120 | 0.823 | 1.29 |
| 200 | 3 | 0.292 | 0.125 | 0.903 | 1.18 |
| 200 | 5 | 0.375 | 0.092 | 0.892 | 1.27 |
| 200 | 8 | 0.625 | 0.109 | 0.859 | 1.37 |

Overlap is 20, 30 and 40 words for the three sizes. Times were measured on a T4 GPU and include refusals.

The answers of three configurations were then judged for relevance (the answer gives what was asked, or correctly refuses), faithfulness (every claim is supported by the retrieved context) and hallucination rate (share of all answers with at least one unsupported claim).

| Configuration | Relevant answers (of 24) | Faithful written answers | Hallucination rate | Refusals of answerable questions |
| --- | --- | --- | --- | --- |
| 150 words, k = 5 | 14 | 10 of 22 | 40% | 2 |
| 150 words, k = 8 | 18 | 14 of 23 | 30% | 1 |
| 100 words, k = 8 | 14 | 13 of 21 | 27% | 3 |

We selected 150 words with k = 8, which gives the most relevant answers and the fewest wrong refusals.

### 4.5 When the answer is absent

In the three judged configurations, all six unanswerable questions were refused. The two refusal levels behave differently:

- An off-topic question (a chocolate cake recipe) finds no passage above the threshold. It was refused in 0.1 s without calling the model.
- A question close to the corpus (the electricity cost in euros of a benchmark) passes the threshold. The model read the passages and refused, after 30.2 s on a CPU laptop.

Some model refusals did not use the required sentence. The automatic exact-match rate, between 4 and 6 of 6 across the nine configurations, therefore underestimates correct refusals.

### 4.6 Response time

On the 8 GB laptop without a GPU, a sample question took 40.8 s with k = 5. On a T4 GPU, a sample question took 1.4 s in the application, and the mean time per evaluation question stayed between 1.05 and 1.37 s. These measurements use different questions and are only indicative.

## 5. Critical analysis and limitations

### 5.1 Questions on classical NLP

**What information is lost during preprocessing?** Page layout, table and formula structure, word order (in Bag-of-Words), casing, inflection, stop words including negations, and non-alphabetic terms such as numbers or “3D”. Numbers are often what a question about a paper asks for, so this filtered text is used only for the classical representations, not for RAG.

**What are the limitations of Bag-of-Words?** It ignores word order and context, gives very sparse high-dimensional vectors, and treats synonyms as unrelated dimensions.

**How does TF-IDF improve on word frequency?** It lowers the weight of terms found in many documents and raises the weight of terms that distinguish a document. It still cannot relate different words with the same meaning.

**What does LDA reveal?** It recovers much of the category structure without labels, especially Robotics, NLP and Security. Vision has no topic of its own and Databases shares one with retrieval. With 80 documents, the result depends on the random seed.

### 5.2 Questions on embeddings

**Word and document embeddings.** A word embedding represents one word; a document or sentence embedding represents a whole text in one vector.

**Why can similar sentences have very different TF-IDF vectors?** TF-IDF has one dimension per term. Two sentences that mean the same with different words share no dimension, and their similarity is zero.

**Advantages of contextual embeddings.** The vector of a word depends on its sentence, which separates the senses of ambiguous words and captures word order and relations.

**When is keyword search preferable?** For exact names, acronyms, identifiers and error codes, when results must be easy to explain, or when resources are very limited.

### 5.3 Pre-training and fine-tuning

Pre-training learns general language patterns from a very large corpus without task labels. Fine-tuning adapts these weights to a specific task with a smaller labelled dataset and a small learning rate. In our case it gives DistilBERT a clear advantage with only 3,500 training examples.

### 5.4 Where the RAG fails

Retrieval usually finds the right paper (paper precision 0.82 to 0.94) but less often the expected page. A correct passage does not guarantee a correct answer. Errors observed with the 2B model include:

- reading the wrong column of a table (15.0% instead of 34.9% of inappropriate calls prevented);
- confusing two variants of a method (a planning time of 0.02 s attributed to the wrong variant);
- turning a ciphertext capacity into a shard size;
- adding an unsupported comparison or explanation to a correct figure.

Citations therefore do not prove that an answer is right. Showing the passages lets the user check them, which matters as much as the refusal rule.

### 5.5 Limitations

- The corpus is small, recent and in English only, with one label per paper.
- PDF extraction flattens tables and formulas, and scanned documents are not supported.
- The search and RAG test sets are small. With six unanswerable questions, one answer changes the rate by 17 points.
- Evaluation questions mostly target first pages and name the method, so scores are probably optimistic.
- The retrieval configuration was chosen on the same questions used to measure it.
- Questions and relevance judgments were produced with an LLM, which introduces possible bias.
- Each classifier was trained with one seed and little hyperparameter tuning. The LSTM scored 0.839 on a CPU laptop and 0.871 on the T4.
- The classifier always chooses one of five categories, even for unrelated documents.
- The application has no conversation memory, shares uploads between sessions and summarizes only the beginning of a document.

## 6. Conclusion and possible improvements

The project delivers a complete pipeline from PDF files to sourced answers. Semantic search clearly outperformed TF-IDF on paraphrased queries, and fine-tuned DistilBERT reduced classification errors by about a third compared with a BiLSTM. The RAG assistant refused all unanswerable questions in the judged configurations, but 27% to 40% of its answers still contained an unsupported claim. Faithfulness, more than retrieval of the right paper, is the main weakness.

The most promising improvements are:

1. a larger generation model;
2. a reranker to place the most useful passages first;
3. table-aware PDF extraction;
4. an automatic check that each cited figure appears in its passage;
5. a separate, larger test set with human annotation.


## References

- arXiv API and terms of use: https://info.arxiv.org/help/api/tou.html
- spaCy: https://spacy.io · NLTK: https://www.nltk.org · scikit-learn: https://scikit-learn.org
- Blei, Ng and Jordan (2003). Latent Dirichlet Allocation.
- Reimers and Gurevych (2019). Sentence-BERT.
- Hochreiter and Schmidhuber (1997). Long Short-Term Memory.
- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT.
- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
- FAISS: https://github.com/facebookresearch/faiss
- Qwen models: https://huggingface.co/Qwen · Ollama: https://ollama.com
- Streamlit: https://streamlit.io
