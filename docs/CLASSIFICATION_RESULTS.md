# LSTM vs DistilBERT

Task: predict the arXiv category from title and abstract.
3,500 train / 750 validation / 750 test, both models trained on a Colab T4 GPU.

| Model | Accuracy | Macro F1 | Training time | Epochs |
|---|---|---|---|---|
| BiLSTM | 0.871 | 0.871 | 21 s | 10 |
| DistilBERT | 0.917 | 0.917 | 265 s | 3 |

## Analysis
- DistilBERT makes 62 errors against 97, thanks to pre-trained language knowledge.
- The LSTM over-predicts cs.CL (precision 0.796, DistilBERT 0.949).
- Vision and Robotics are the main confusion of DistilBERT (20 errors), possibly
  because many papers belong to both fields.
- The LSTM remains attractive when compute is limited.

## Pre-training vs fine-tuning
Pre-training learns general language patterns from a very large corpus without task labels.
Fine-tuning adapts these weights to a specific task with a smaller labelled dataset
and a small learning rate.

## Limitations
- One random seed, little hyperparameter tuning.
- The LSTM has no pre-trained word embeddings.
- The LSTM scored 0.839 on a CPU laptop and 0.871 on Colab with the same seed.
- One label per paper, although categories overlap.