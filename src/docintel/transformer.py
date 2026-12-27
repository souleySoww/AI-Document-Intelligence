"""Fine-tune DistilBERT on the same splits as the LSTM."""

import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from docintel import config
from docintel.dataset import LABELS, SPLIT_DIR
from docintel.metrics import compute_metrics, save_results

MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = config.PROJECT_ROOT / "models" / "distilbert"
MAX_LENGTH = 256
EPOCHS = 3


def make_loader(data, tokenizer, shuffle=False):
    """Tokenize each batch on the fly, padded to its longest text."""

    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenizer(
            list(texts), truncation=True, max_length=MAX_LENGTH,
            padding=True, return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels)
        return batch

    rows = list(zip(data["text"], data["label"]))
    return DataLoader(rows, batch_size=32, shuffle=shuffle, collate_fn=collate)



def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y_true += batch.pop("labels").tolist()
            y_pred += model(**batch).logits.argmax(dim=1).tolist()
    return y_true, y_pred



def main():
    torch.manual_seed(config.RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    loaders = {
        name: make_loader(
            pd.read_csv(SPLIT_DIR / f"{name}.csv"), tokenizer, name == "train"
        )
        for name in ("train", "validation", "test")

    }

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    steps = EPOCHS * len(loaders["train"])
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best_f1 = 0.0
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in loaders["train"]:
            optimizer.zero_grad()
            model(**batch.to(device)).loss.backward()
            optimizer.step()
            scheduler.step()

        scores = compute_metrics(*predict(model, loaders["validation"], device))
        print(f"epoch {epoch}: validation macro F1 = {scores["macro_f1"]:.3f}")
        if scores["macro_f1"] > best_f1 :
            best_f1 = scores["macro_f1"]
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
    duration = time.time() - start
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    y_true, y_pred = predict(model, loaders["test"], device)
    results = compute_metrics(y_true, y_pred)
    print(results)
    save_results(
        "distilbert",
        results | {"train_seconds": duration, "device": device,
                   "y_true": y_true, "y_pred": y_pred},

        )


if __name__ == "__main__":
    main()