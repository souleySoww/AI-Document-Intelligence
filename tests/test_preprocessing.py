from docintel.preprocessing import load_nlp, preprocess


def test_preprocess_lemmatizes_and_filters():
    tokens = next(preprocess(load_nlp(), ["The robots are running in 3 labs."]))

    assert tokens == ["robot", "run", "lab"]