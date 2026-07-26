import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sampling_strategies import greedy_sampling, temperature_sampling, top_k_sampling, top_p_sampling


POETRY_CORPUS_TEXT = """
Shall I compare thee to a summer's day?
Thou art more lovely and more temperate.
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date.
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature's changing course untrimm'd;
But thy eternal summer shall not fade
Nor lose possession of that fair thou ow'st;
Nor shall Death brag thou wander'st in his shade,
When in eternal lines to time thou grow'st:
So long as men can breathe or eyes can see,
So long lives this, and this gives life to thee.

Look in thy glass, and tell the face thou viewest
Now is the time that face should form another;
Whose fresh repair if now thou not renewest,
Thou dost beguile the world, unbless some mother.
For where is she so fair whose uneared womb
Disdains the tillage of thy husbandry?
Or who is he so fond will be the tomb
Of his self-love, to stop posterity?
Thou art thy mother's glass, and she in thee
Calls back the lovely April of her prime:
So thou through windows of thine age shall see
Despite of wrinkles this thy golden time.
But if thou live, remembered not to be,
Die single, and thine image dies with thee.
"""

class CharDataset(Dataset):
    def __init__(self, text, seq_length=50):
        chars = sorted(list(set(text)))
        self.char2idx = {c: i for i, c in enumerate(chars)}
        self.idx2char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

        self.input_seqs = []
        self.target_chars = []

        for i in range(0, len(text) - seq_length):
            seq_in = text[i:i + seq_length]
            char_out = text[i + seq_length]
            self.input_seqs.append([self.char2idx[c] for c in seq_in])
            self.target_chars.append(self.char2idx[char_out])

    def __len__(self):
        return len(self.target_chars)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.input_seqs[idx], dtype=torch.long),
            torch.tensor(self.target_chars[idx], dtype=torch.long)
        )


class CharLSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.lstm(self.embedding(x), hidden)
        out = self.fc(out[:, -1, :])
        return out, hidden


def train_char_lstm(text, seq_length=50, epochs=15, batch_size=64, lr=0.003):
    dataset = CharDataset(text, seq_length=seq_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = CharLSTMModel(vocab_size=dataset.vocab_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    print(f"Training Char-LSTM ({epochs} epochs, vocab_size={dataset.vocab_size})...")
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for x_b, y_b in loader:
            optimizer.zero_grad()
            logits, _ = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(y_b)

        avg_loss = epoch_loss / len(dataset)
        losses.append(avg_loss)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {avg_loss:.4f}")

    return model, dataset, losses


def generate_text(model, dataset, seed_text="Shall I compare", gen_length=300, strategy="temperature", temp=1.0, k=5, p=0.9):
    model.eval()
    char2idx = dataset.char2idx
    idx2char = dataset.idx2char
    seq_len = 50

    # Ensure seed is valid
    seed_indices = [char2idx.get(c, 0) for c in seed_text.lower()]
    if len(seed_indices) < seq_len:
        seed_indices = [0] * (seq_len - len(seed_indices)) + seed_indices
    else:
        seed_indices = seed_indices[-seq_len:]

    generated = list(seed_text)

    with torch.no_grad():
        for _ in range(gen_length):
            x_in = torch.tensor([seed_indices], dtype=torch.long)
            logits, _ = model(x_in)
            logits = logits[0]

            if strategy == "greedy":
                next_idx = greedy_sampling(logits)
            elif strategy == "temperature":
                next_idx = temperature_sampling(logits, temperature=temp)
            elif strategy == "top_k":
                next_idx = top_k_sampling(logits, k=k, temperature=temp)
            elif strategy == "top_p":
                next_idx = top_p_sampling(logits, p=p, temperature=temp)
            else:
                next_idx = greedy_sampling(logits)

            next_char = idx2char.get(next_idx, " ")
            generated.append(next_char)
            seed_indices = seed_indices[1:] + [next_idx]

    return "".join(generated)


if __name__ == "__main__":
    model, ds, losses = train_char_lstm(POETRY_CORPUS_TEXT, epochs=10)
    sample_text = generate_text(model, ds, seed_text="Shall I compare", gen_length=150, strategy="temperature", temp=0.8)
    print("\n--- Generated Sample Poem ---")
    print(sample_text)
