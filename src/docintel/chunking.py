"""Split the documents into overlapping chunks."""

import json
import re
from docintel import config
from docintel.extraction import OUTPUT_PATH as DOCUMENTS_PATH

CHUNKS_PATH = config.PROCESSED_DIR / "chunks.jsonl"
CHUNK_SIZE = 150
OVERLAP = 30
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
VENUE = re.compile(r"Proceedings|Conference|Journal|Transactions|arXiv|doi|In Proc|pp\.")


def is_bibliography(text):
    """Heuristic: many publication years together with many venue names."""
    return len(YEAR.findall(text)) >= 4 and len(VENUE.findall(text)) >= 2

def chunk_pages(pages, size=CHUNK_SIZE, overlap=OVERLAP):
    """Split each page into windows of words that share `overlap` words."""
    if not 0 < overlap < size :
        raise ValueError("overlap must be between 0 and size -1")

    chunks = []
    for number, page in enumerate(pages, start=1):
        words = page.split()
        for start in range(0, len(words), size - overlap):
            text = " ".join(words[start: start + size])
            chunks.append({"page": number, "text": text})
            # Stop once the end of the page is reached
            if start + size >= len(words):
                break
    return chunks 



def main():
    total = 0
    with DOCUMENTS_PATH.open(encoding="utf-8") as source, CHUNKS_PATH.open(
        "w", encoding="utf-8"
    ) as output :
        for line in source :
            document = json.loads(line)
            for chunk in chunk_pages(document["pages"]):
                if is_bibliography(chunk["text"]):
                    continue
                record = {"chunk_id": total, "arxiv_id": document["arxiv_id"]} | chunk
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                total += 1
    print(f"Created {total} chunks")



if __name__ == "__main__" :
    main()