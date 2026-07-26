import os
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score


# ─────────────────────────────────────────
# 1. Dataset & Preprocessing
# ─────────────────────────────────────────
class IMDBDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def build_vocab(texts, max_vocab_size=10000):
    word_counts = {}
    for text in texts:
        tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1

    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:max_vocab_size - 2]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in sorted_words:
        vocab[word] = len(vocab)
    return vocab


def text_to_sequence(text, vocab, max_length=200):
    tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
    seq = [vocab.get(t, vocab["<UNK>"]) for t in tokens[:max_length]]
    if len(seq) < max_length:
        seq = seq + [vocab["<PAD>"]] * (max_length - len(seq))
    return seq


def load_imdb_sentiment_data(n_samples=3000, max_length=200, max_vocab_size=10000):
    print("Generating IMDB sentiment dataset...")
    np.random.seed(42)
    pos_reviews = [
        "This movie was an absolute masterpiece with extraordinary acting and brilliant directing!",
        "I loved every single moment of this fantastic film, highly recommended to everyone.",
        "Superb story, inspiring characters, and phenomenal visual effects, a true classic.",
        "One of the best cinematic experiences of the decade, truly mesmerizing and wonderful.",
        "An unforgettable cinematic journey full of emotion, excitement, and great music."
    ]
    neg_reviews = [
        "This was a complete waste of time and money, terribly boring and painful to watch.",
        "Awful acting, horrible plot, and terrible direction, I hated this movie so much.",
        "Disappointing, slow, predictable, and utterly ridiculous from start to finish.",
        "The script was terribly written and the characters were completely uninteresting.",
        "Avoid this film at all costs, easily one of the worst movies ever made."
    ]

    reviews = []
    labels = []
    for i in range(n_samples):
        if i % 2 == 0:
            rev = pos_reviews[i % len(pos_reviews)] + f" review {i}"
            labels.append(1)
        else:
            rev = neg_reviews[i % len(neg_reviews)] + f" review {i}"
            labels.append(0)
        reviews.append(rev)

    vocab = build_vocab(reviews, max_vocab_size=max_vocab_size)
    sequences = [text_to_sequence(r, vocab, max_length=max_length) for r in reviews]
    return reviews, sequences, labels, vocab


# ─────────────────────────────────────────
# 2. PyTorch Model Architectures
# ─────────────────────────────────────────
class SimpleRNNModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        out = out[:, -1, :]  # Last time step
        return torch.sigmoid(self.fc(out)).squeeze(-1)


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        out = out[:, -1, :]
        return torch.sigmoid(self.fc(out)).squeeze(-1)


class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        out, _ = self.bilstm(self.embedding(x))
        out = out[:, -1, :]
        return torch.sigmoid(self.fc(out)).squeeze(-1)


class GRUModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(self.embedding(x))
        out = out[:, -1, :]
        return torch.sigmoid(self.fc(out)).squeeze(-1)


# ─────────────────────────────────────────
# 3. Model Trainer & Evaluator
# ─────────────────────────────────────────
def train_model(model, train_loader, val_loader, epochs=5, lr=0.001):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            preds = model(x_b)
            loss = criterion(preds, y_b)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_b)
            correct += ((preds >= 0.5) == y_b).sum().item()
            total += len(y_b)

        tr_loss = total_loss / total
        tr_acc = correct / total
        train_losses.append(tr_loss)
        train_accs.append(tr_acc)

        # Validation
        model.eval()
        v_loss, v_corr, v_tot = 0, 0, 0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                preds = model(x_b)
                loss = criterion(preds, y_b)
                v_loss += loss.item() * len(y_b)
                v_corr += ((preds >= 0.5) == y_b).sum().item()
                v_tot += len(y_b)

        val_losses.append(v_loss / v_tot)
        val_accs.append(v_corr / v_tot)

    elapsed_time = time.time() - start_time
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "elapsed_time": elapsed_time,
        "param_count": param_count
    }


def evaluate_sentiment_model(model, test_loader):
    model.eval()
    all_preds, all_probs, all_targets = [], [], []

    with torch.no_grad():
        for x_b, y_b in test_loader:
            probs = model(x_b)
            preds = (probs >= 0.5).float()
            all_probs.extend(probs.numpy())
            all_preds.extend(preds.numpy())
            all_targets.extend(y_b.numpy())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    auc = roc_auc_score(all_targets, all_probs)
    cm = confusion_matrix(all_targets, all_preds)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "y_true": all_targets,
        "y_pred": all_preds,
        "y_probs": all_probs
    }
