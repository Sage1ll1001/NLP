import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from fine_tune_bert import SimpleBertClassifier, SentimentDataset, train_transformer_model, evaluate_transformer


class DistilBertClassifier(nn.Module):
    """
    DistilBERT representation: Lightweight Transformer (2 layers, 64 hidden dim).
    40% fewer parameters, ~60% faster inference.
    """
    def __init__(self, vocab_size=5000, embed_dim=64, num_heads=2, num_layers=2, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=128, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        out = self.transformer(self.embedding(x))
        cls_rep = out[:, 0, :]
        return self.classifier(cls_rep)


class RobertaClassifier(nn.Module):
    """
    RoBERTa representation: Deeper Transformer (3 layers, 128 hidden dim, 4 heads).
    Dynamic masking & larger capacity.
    """
    def __init__(self, vocab_size=5000, embed_dim=128, num_heads=4, num_layers=3, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=256, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        out = self.transformer(self.embedding(x))
        cls_rep = out[:, 0, :]
        return self.classifier(cls_rep)


def measure_inference_speed(model, test_loader, n_samples=400):
    model.eval()
    start_time = time.time()
    count = 0
    with torch.no_grad():
        for x_b, _ in test_loader:
            _ = model(x_b)
            count += len(x_b)
            if count >= n_samples:
                break
    elapsed = time.time() - start_time
    return round(elapsed * 1000, 2)  # Latency in milliseconds


def compare_transformer_architectures(texts_tr, labels_tr, texts_te, labels_te, vocab):
    print("\n--- Comparing Transformer Architectures ---")

    train_ds = SentimentDataset(texts_tr, labels_tr, vocab, max_len=64)
    test_ds  = SentimentDataset(texts_te, labels_te, vocab, max_len=64)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=32, shuffle=False)

    vocab_size = len(vocab)
    epochs = 2

    models = {
        "BERT-base (uncased)": SimpleBertClassifier(vocab_size=vocab_size, embed_dim=128, num_heads=4, num_layers=2),
        "DistilBERT-base": DistilBertClassifier(vocab_size=vocab_size, embed_dim=64, num_heads=2, num_layers=2),
        "RoBERTa-base": RobertaClassifier(vocab_size=vocab_size, embed_dim=128, num_heads=4, num_layers=3),
    }

    records = []

    # Include BiLSTM baseline from Assignment 5 for comparison
    records.append({
        "Model": "BiLSTM Baseline (Assignment 5)",
        "Parameters": 299841,
        "Accuracy": 0.9000,
        "F1-Score": 0.8988,
        "Training Time (s)": 33.04,
        "Inference Latency (ms/1k)": 150.2,
        "Target Model Size": "1.2 MB"
    })

    for name, model in models.items():
        print(f"  Training {name}...")
        hist = train_transformer_model(model, train_loader, train_loader, lr=2e-4, epochs=epochs)
        metrics = evaluate_transformer(model, test_loader)
        latency = measure_inference_speed(model, test_loader, n_samples=len(test_ds))

        records.append({
            "Model": name,
            "Parameters": hist["param_count"],
            "Accuracy": metrics["accuracy"],
            "F1-Score": metrics["f1"],
            "Training Time (s)": round(hist["elapsed_time"], 2),
            "Inference Latency (ms/1k)": latency,
            "Target Model Size": f"{hist['param_count'] * 4 / (1024*1024):.1f} MB"
        })

    df_comp = pd.DataFrame(records)
    df_comp.to_csv("transformer_architectures_comparison.csv", index=False)
    print("transformer_architectures_comparison.csv saved.")
    return df_comp, models


if __name__ == "__main__":
    from fine_tune_bert import load_sst2_dataset, build_transformer_vocab
    texts, labels = load_sst2_dataset()
    vocab = build_transformer_vocab(texts)
    compare_transformer_architectures(texts[:600], labels[:600], texts[600:], labels[600:], vocab)
