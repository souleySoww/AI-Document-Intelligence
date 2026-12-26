import torch

from docintel.lstm import UNK, LSTMClassifier, build_vocab, collate, encode


def test_unknown_words_map_to_unk():
    vocab = build_vocab(["robot arm", "robot"])

    assert encode("robot zebra", vocab).tolist() == [vocab["robot"], UNK]


def test_model_returns_one_score_per_class():
    vocab = {"robot": 2}
    batch = [(encode("robot", vocab), 0), (encode("robot robot robot", vocab), 1)]
    ids, lengths, _ = collate(batch)

    logits = LSTMClassifier(vocab_size=3, n_classes=5)(ids, lengths)

    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()