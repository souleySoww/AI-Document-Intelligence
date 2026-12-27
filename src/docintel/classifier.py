"""Classify a document with the fine-tuned DistilBERT."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from docintel import config
from docintel.dataset import LABELS
from docintel.transformer import MAX_LENGTH, MODEL_DIR


class Classifier:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer


    @classmethod
    def load(cls):
        if not MODEL_DIR.exists():
            raise FileNotFoundError(f"No trained model in {MODEL_DIR}")
        return cls(
            AutoModelForSequenceClassification.from_pretrained(MODEL_DIR),
            AutoTokenizer.from_pretrained(MODEL_DIR)
        )



    def predict(self, text):
        """Return the category name and its probability."""
        inputs = self.tokenizer(
            text, truncation=True, max_length=MAX_LENGTH,return_tensors="pt"
        )
        with torch.no_grad():
            probabilities = self.model(**inputs).logits.softmax(dim=1)[0]
        best = int(probabilities.argmax())
        return config.CATEGORIES[LABELS[best]], float(probabilities[best])

    
