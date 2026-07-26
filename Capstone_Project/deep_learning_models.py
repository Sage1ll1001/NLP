"""
Capstone Project — Deep Learning Models
LSTM, BiLSTM, Transformer Encoder (BERT-style) for sentiment & moderation tasks.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from preprocessing import texts_to_sequences


# ── Dataset ───────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels):
        self.X = torch.tensor(sequences, dtype=torch.long)
        if isinstance(labels[0], (list, np.ndarray)):
            self.y = torch.tensor(labels, dtype=torch.float)
        else:
            self.y = torch.tensor(labels, dtype=torch.long)
        self.multilabel = self.y.dim() > 1

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── LSTM / BiLSTM ─────────────────────────────────────────────────────────────

class SentimentLSTM(nn.Module):
    """Bidirectional LSTM for binary/multi-label text classification."""
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64,
                 num_layers: int = 1, num_classes: int = 2, bidirectional: bool = True,
                 multilabel: bool = False):
        super().__init__()
        self.multilabel = multilabel
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm       = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                                  batch_first=True, bidirectional=bidirectional,
                                  dropout=0.2 if num_layers > 1 else 0.0)
        factor = 2 if bidirectional else 1
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * factor, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        emb = self.embedding(x)
        out, (hn, _) = self.lstm(emb)
        if self.lstm.bidirectional:
            h = torch.cat([hn[-2], hn[-1]], dim=1)
        else:
            h = hn[-1]
        return self.classifier(h)


# ── Transformer Encoder (BERT-style) ─────────────────────────────────────────

class TransformerClassifier(nn.Module):
    """Lightweight Transformer Encoder for classification."""
    def __init__(self, vocab_size: int, embed_dim: int = 128, num_heads: int = 4,
                 num_layers: int = 2, num_classes: int = 2, multilabel: bool = False):
        super().__init__()
        self.multilabel = multilabel
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc    = nn.Parameter(torch.zeros(1, 256, embed_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=256,
            batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.classifier  = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        seq_len = x.size(1)
        emb = self.embedding(x) + self.pos_enc[:, :seq_len, :]
        out = self.transformer(emb)
        return self.classifier(out[:, 0, :])


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, epochs: int = 3,
                lr: float = 1e-3, multilabel: bool = False):
    """Generic training loop for LSTM/Transformer models."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    start   = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            out  = model(x_b)
            if multilabel:
                loss = criterion(out, y_b)
            else:
                loss = criterion(out, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(y_b)

        tr_loss = total_loss / len(train_loader.dataset)
        history["train_loss"].append(tr_loss)

        # Validation
        model.eval()
        v_loss, all_preds, all_labels = 0, [], []
        with torch.no_grad():
            for x_b, y_b in val_loader:
                out  = model(x_b)
                if multilabel:
                    loss = criterion(out, y_b)
                    preds = (torch.sigmoid(out) >= 0.5).int()
                    all_preds.append(preds.numpy())
                    all_labels.append(y_b.int().numpy())
                else:
                    loss  = criterion(out, y_b)
                    preds = torch.argmax(out, dim=-1)
                    all_preds.extend(preds.numpy())
                    all_labels.extend(y_b.numpy())
                v_loss += loss.item() * len(y_b)

        val_loss = v_loss / len(val_loader.dataset)
        history["val_loss"].append(val_loss)

        if multilabel:
            ap = np.vstack(all_preds)
            al = np.vstack(all_labels)
            acc = (ap == al).all(axis=1).mean()
        else:
            acc = accuracy_score(all_labels, all_preds)

        history["val_acc"].append(acc)
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {acc:.4f}")

    history["elapsed"] = time.time() - start
    history["param_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return history


def evaluate_model(model, test_loader, multilabel: bool = False):
    """Evaluate a trained model on the test set."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x_b, y_b in test_loader:
            out = model(x_b)
            if multilabel:
                preds = (torch.sigmoid(out) >= 0.5).int().numpy()
                all_preds.append(preds)
                all_labels.append(y_b.int().numpy())
            else:
                preds = torch.argmax(out, dim=-1).numpy()
                all_preds.extend(preds)
                all_labels.extend(y_b.numpy())

    if multilabel:
        all_preds  = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        acc     = (all_preds == all_labels).all(axis=1).mean()
        macro_f1= f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return {"accuracy": acc, "f1": macro_f1, "y_pred": all_preds, "y_true": all_labels}
    else:
        acc  = accuracy_score(all_labels, all_preds)
        f1   = f1_score(all_labels, all_preds, zero_division=0)
        cm   = confusion_matrix(all_labels, all_preds)
        return {"accuracy": acc, "f1": f1, "cm": cm,
                "y_pred": all_preds, "y_true": all_labels}


def build_and_train_sentiment_dl(texts_tr, labels_tr, texts_te, labels_te,
                                  vocab, max_len: int = 64):
    """Train LSTM and Transformer on sentiment data; returns metrics + models."""
    seqs_tr = texts_to_sequences(texts_tr, vocab, max_len)
    seqs_te = texts_to_sequences(texts_te, vocab, max_len)

    tr_ds   = TextDataset(seqs_tr, labels_tr)
    te_ds   = TextDataset(seqs_te, labels_te)
    tr_dl   = DataLoader(tr_ds, batch_size=32, shuffle=True)
    te_dl   = DataLoader(te_ds, batch_size=32)

    vs = len(vocab)
    results = {}

    print("  Training BiLSTM for sentiment...")
    lstm = SentimentLSTM(vocab_size=vs, embed_dim=64, hidden_dim=64)
    h_lstm = train_model(lstm, tr_dl, te_dl, epochs=3, lr=5e-4)
    ev_lstm = evaluate_model(lstm, te_dl)
    results["BiLSTM"] = {**ev_lstm, "history": h_lstm}

    print("  Training Transformer (BERT-style) for sentiment...")
    bert = TransformerClassifier(vocab_size=vs, embed_dim=128, num_heads=4, num_layers=2)
    h_bert = train_model(bert, tr_dl, te_dl, epochs=3, lr=5e-4)
    ev_bert = evaluate_model(bert, te_dl)
    results["Transformer"] = {**ev_bert, "history": h_bert}

    return results, lstm, bert, tr_dl, te_dl


def build_and_train_moderation_dl(texts_tr, labels_tr, texts_te, labels_te,
                                   vocab, max_len: int = 64):
    """Train Transformer for multi-label moderation."""
    seqs_tr = texts_to_sequences(texts_tr, vocab, max_len)
    seqs_te = texts_to_sequences(texts_te, vocab, max_len)

    tr_ds = TextDataset(seqs_tr, labels_tr)
    te_ds = TextDataset(seqs_te, labels_te)
    tr_dl = DataLoader(tr_ds, batch_size=32, shuffle=True)
    te_dl = DataLoader(te_ds, batch_size=32)

    vs = len(vocab)
    print("  Training Transformer for content moderation (6-label)...")
    mod_model = TransformerClassifier(
        vocab_size=vs, embed_dim=128, num_heads=4, num_layers=2,
        num_classes=6, multilabel=True
    )
    h = train_model(mod_model, tr_dl, te_dl, epochs=3, lr=5e-4, multilabel=True)
    ev = evaluate_model(mod_model, te_dl, multilabel=True)
    return ev, mod_model, h


if __name__ == "__main__":
    from preprocessing import generate_sentiment_dataset, build_vocab, clean_text
    from sklearn.model_selection import train_test_split

    df = generate_sentiment_dataset(400)
    texts  = [clean_text(t) for t in df["text"].tolist()]
    labels = df["label"].tolist()
    vocab  = build_vocab(texts)

    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, random_state=42)
    results, lstm, bert, _, _ = build_and_train_sentiment_dl(X_tr, y_tr, X_te, y_te, vocab)
    print("BiLSTM:", results["BiLSTM"]["accuracy"])
    print("Transformer:", results["Transformer"]["accuracy"])
