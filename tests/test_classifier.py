from types import SimpleNamespace

import torch

from docintel.classifier import Classifier


class FakeModel:
    def eval(self):
        return self

    def __call__(self, **inputs):
        return SimpleNamespace(logits=torch.tensor([[0.0, 0.0, 5.0, 0.0, 0.0]]))


def test_predict_returns_category_name_and_probability():
    classifier = Classifier(FakeModel(), lambda text, **kwargs: {})

    category, probability = classifier.predict("a robot arm")

    assert category == "Robotics"
    assert probability > 0.9