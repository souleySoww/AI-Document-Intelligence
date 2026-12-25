"""Tokenize, filter and lemmatize the corpus with spaCy."""

import json
from collections import Counter

import pandas as pd
import spacy

from docintel import config

INPUT_PATH = config.PROCESSED_DIR / "documents.jsonl"
OUTPUT_PATH = config.PROCESSED_DIR / "tokens.jsonl"

# Frequent in scientific papers but carry no topic information
DOMAIN_STOP_WORDS = {"et", "al", "fig", "figure", "eq", "section", "appendix", 
                     "arxiv", "url", "preprint"}


def load_nlp():
    """Load spaCy without the components we do not need."""
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


def is_useful(token):
    """Keep alphabetic words that are not general or domain stop words."""
    return (
        token.is_alpha
        and not token.is_stop
        and len(token) > 1
        and token.lemma_.lower() not in DOMAIN_STOP_WORDS
    )


def preprocess(nlp, texts):
    """Yield the list of lemmas of each text."""
    for doc in nlp.pipe(texts, batch_size=20):
        yield [token.lemma_.lower() for token in doc if is_useful(token)]


def main():
    nlp = load_nlp()
    vocabulary = Counter()

    with INPUT_PATH.open(encoding="utf-8") as source, OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as output:
        for line in source:
            record = json.loads(line)
            tokens = [t for page in preprocess(nlp, record["pages"]) for t in page]
            vocabulary.update(tokens)
            result = {"arxiv_id": record["arxiv_id"], "tokens": tokens}
            output.write(json.dumps(result) + "\n")

    table = pd.DataFrame(vocabulary.most_common(), columns=["term", "count"])
    table.to_csv(config.PROCESSED_DIR / "vocabulary.csv", index=False)

    print(f"Tokens: {sum(vocabulary.values())}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(table.head(20).to_string(index=False))


if __name__ == "__main__":
    main()