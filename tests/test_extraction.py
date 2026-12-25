from docintel.extraction import clean_text


def test_clean_text_repairs_pdf_artifacts():
    raw = "The ﬁrst informa-\ntion\n12\nis  here"

    assert clean_text(raw) == "The first information is here"