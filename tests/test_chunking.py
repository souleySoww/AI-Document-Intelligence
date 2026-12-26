import pytest

from docintel.chunking import chunk_pages, is_bibliography


def test_chunks_overlap_and_keep_the_page_number():
    chunks = chunk_pages(["a b c d e f", "g h"], size=4, overlap=2)

    assert chunks == [
        {"page": 1, "text": "a b c d"},
        {"page": 1, "text": "c d e f"},
        {"page": 2, "text": "g h"},
    ]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_pages(["a b"], size=2, overlap=2)


def test_bibliography_chunks_are_detected():
    references = (
        "A. Smith. 2020. Indexes. Proceedings of VLDB. "
        "B. Lee. 2021. Graphs. arXiv. C. Wu. 2022. Keys. Journal of Data. "
        "D. Kim. 2023. Trees."
    )

    assert is_bibliography(references)
    assert not is_bibliography("In 2020 and 2021, learned indexes became popular.")