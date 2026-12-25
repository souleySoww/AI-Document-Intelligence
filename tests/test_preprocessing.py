from docintel.preprocessing import load_nlp, preprocess


def test_preprocess_lemmatizes_and_filters():
    tokens = next(preprocess(load_nlp(), ["The robots are running in 3 labs."]))

    assert tokens == ["robot", "run", "lab"]


def test_preprocess_removes_domain_stop_words():
    tokens = next(preprocess(load_nlp(), ["Figure 2 and Smith et al."]))

    assert tokens == ["smith"]