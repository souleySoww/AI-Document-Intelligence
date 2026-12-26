"""Train a bidirectional LSTM classifier."""

import re
import time
from collections import Counter

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

from docintel import config
from docintel.dataset import LABELS, SPLIT_DIR
from docintel.metrics import compute_metrics, save_results

PAD, UNK = 0, 1
MAX_LENGTH = 256
EPOCHS = 10

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(texts, max_size=20000, min_count=2):
    """Map the most frequent words to integer ids."""
    counts = Counter(token for text in texts for token in tokenize(text))
    words = [w for w, c in counts.most_common(max_size) if c >= min_count]
    return {word: index for index, word in enumerate(words, start=2)}


def encode(text, vocab):
    ids = [vocab.get(t, UNK) for t in tokenize(text)[:MAX_LENGTH]]
    return torch.tensor(ids or [UNK])


def collate(batch):
    """Pad the sequences of a batch to the same length."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded = pad_sequence(sequences, batch_first=True, padding_value=PAD)
    return padded, lengths, torch.tensor(labels)



class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, embedding_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(2 * hidden_dim, n_classes)


    def forward(self, ids, lengths):
        packed = pack_padded_sequence(
                    self.embedding(ids),
                    lengths.cpu(),
                    batch_first=True,
                    enforce_sorted=False
                )
        states, _ = pad_packed_sequence(
                        self.lstm(packed)[0],
                        batch_first=True,
                        padding_value=float("-inf")
                    )
        
        # Max pooling over time, padding is ignored thanks to -inf
        return self.output(self.dropout(states.max(dim=1).values))




def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for ids, lengths, labels in loader:
            logits = model(ids.to(device), lengths)
            y_pred += logits.argmax(dim=1).cpu().tolist()
            y_true += labels.tolist()
    return y_true, y_pred



def main():
    
    torch.manual_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = {
        name: pd.read_csv(SPLIT_DIR / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    vocab = build_vocab(parts["train"]["text"])
    loaders = {
        name: DataLoader(
            [(encode(t, vocab), y) for t, y in zip(part["text"], part["label"])],
            batch_size=64,
            shuffle=name == "train",
            collate_fn= collate,
        )
        for name, part in parts.items()
    }


    model = LSTMClassifier(len(vocab) + 2, len(LABELS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.CrossEntropyLoss()
    best_f1, best_state = 0.0, None
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids, lengths, labels in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_function(model(ids.to(device), lengths, ), labels.to(device))
            loss.backward()
            optimizer.step()

        scores = compute_metrics(*predict(model, loaders["validation"], device))
        print(f"epoch {epoch}: validation macro F1 = {scores["macro_f1"]:.3f}")
        if scores ["macro_f1"] > best_f1 :
            best_f1 = scores["macro_f1"]
            best_state = {k: v.clone() for k,v in model.state_dict().items()}

    duration = time.time() - start
    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, loaders["test"], device)
    results = compute_metrics(y_true, y_pred)
    print(results)
    save_results(
        "lstm",
        results | {"train_seconds": duration, "device": device,
                   "y_true": y_true, "y_pred": y_pred
                },
    )


if __name__ == "__main__":
    main()
