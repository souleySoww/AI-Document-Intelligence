import pymupdf

from docintel.stats import pdf_stats


def test_pdf_stats_counts_pages_and_words(tmp_path):
    path = tmp_path / "sample.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "natural language processing")
        document.new_page().insert_text((72, 72), "hello world")
        document.save(path)

    assert pdf_stats(path) == {"n_pages": 2, "n_words": 5}