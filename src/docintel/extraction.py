"""Extract and clean the text of the PDF corpus."""

import json
import re
import unicodedata

import pymupdf

from docintel import config

PDF_DIR = config.RAW_DIR / "pdfs"
OUTPUT_PATH = config.PROCESSED_DIR / "documents.jsonl"


def clean_text(text):
    """Normalize the raw text of one PDF page."""
    # Turn ligatures such as "ﬁ" into regular letters
    text = unicodedata.normalize("NFKC", text)
    # Join words hyphenated at the end of a line
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Drop lines that only contain a number (page numbers)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # Collapse all whitespace into single spaces
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(path):
    """Return the cleaned text of each page."""
    with pymupdf.open(path) as document:
        return [clean_text(page.get_text()) for page in document]


def main():
    paths = sorted(PDF_DIR.glob("*.pdf"))
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for path in paths:
            record = {"arxiv_id": path.stem, "pages": extract_pages(path)}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Extracted {len(paths)} documents to {OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()