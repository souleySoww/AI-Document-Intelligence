"""Download the PDFs of the papers reserved for RAG."""

import time
import urllib.request

import pandas as pd

from docintel import config

PDF_DIR = config.RAW_DIR / "pdfs"
USER_AGENT = "docintel-student-project/0.1"
DELAY_SECONDS = 3


def is_pdf(content):
    """PDF files start with the signature %PDF."""
    return content.startswith(b"%PDF")


def download_pdf(url, destination):
    """Download one PDF and save it only if it is valid."""
    # arXiv asks automated tools to use the export subdomain
    url = url.replace("://arxiv.org", "://export.arxiv.org")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    if not is_pdf(content):
        raise ValueError("The server did not return a PDF")
    destination.write_bytes(content)


def main():
    metadata = pd.read_csv(config.RAW_DIR / "metadata.csv", dtype={"arxiv_id": str})
    papers = metadata[metadata["usage"] == "rag"]
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    failures = []

    for number, paper in enumerate(papers.itertuples(), start=1):
        destination = PDF_DIR / f"{paper.arxiv_id}.pdf"
        if destination.exists():
            continue
        print(f"[{number}/{len(papers)}] {paper.arxiv_id}")
        try:
            download_pdf(paper.pdf_url, destination)
        except (OSError, ValueError) as error:
            print(f"  failed: {error}")
            failures.append(paper.arxiv_id)
        time.sleep(DELAY_SECONDS)

    print(f"PDFs available: {len(list(PDF_DIR.glob('*.pdf')))}/{len(papers)}")
    if failures:
        print(f"Failed: {failures}")


if __name__ == "__main__":
    main()