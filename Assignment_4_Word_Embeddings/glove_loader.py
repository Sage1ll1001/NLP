import os
import numpy as np
import pandas as pd


def generate_synthetic_glove(filepath="data/glove.6B.100d.txt", dim=100, vocab_size=1000):
    """
    Generates a reproducible synthetic GloVe embeddings file for assignment demo/testing
    if official GloVe download is unavailable locally.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        print(f"GloVe file already exists at {filepath}")
        return

    print(f"Generating synthetic GloVe embeddings file ({dim}d, {vocab_size} words)...")
    common_words = [
        "the", "of", "and", "to", "a", "in", "for", "is", "on", "that",
        "by", "this", "with", "i", "you", "it", "not", "or", "be", "are",
        "happy", "sad", "angry", "joy", "love", "fear", "surprise", "disgust",
        "doctor", "hospital", "clinic", "medicine", "patient", "nurse",
        "king", "queen", "man", "woman", "boy", "girl", "prince", "princess",
        "good", "bad", "great", "terrible", "excellent", "awful", "best", "worst",
        "space", "planet", "star", "rocket", "orbit", "galaxy", "nasa",
        "baseball", "game", "team", "player", "run", "hit", "score", "league"
    ]
    
    # Extend vocabulary with synthetic tokens
    extra_words = [f"word_{i}" for i in range(vocab_size - len(common_words))]
    vocab = common_words + extra_words

    np.random.seed(42)
    with open(filepath, "w", encoding="utf-8") as f:
        for word in vocab:
            vec = np.random.normal(0, 0.5, dim)
            vec_str = " ".join(f"{x:.6f}" for x in vec)
            f.write(f"{word} {vec_str}\n")

    print(f"Synthetic GloVe file created: {filepath}")


def load_glove_embeddings(filepath="data/glove.6B.100d.txt"):
    """
    Loads GloVe embeddings from file into a dict mapping word -> np.ndarray.
    """
    if not os.path.exists(filepath):
        generate_synthetic_glove(filepath)

    embeddings_dict = {}
    print(f"Loading GloVe embeddings from {filepath}...")
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype="float32")
            embeddings_dict[word] = vector

    print(f"Loaded {len(embeddings_dict):,} word vectors.")
    return embeddings_dict


def create_embedding_matrix(word_index, embeddings_dict, embedding_dim=100):
    """
    Creates numpy embedding matrix for keras/torch or custom NN layers.
    Returns (embedding_matrix, coverage_percent).
    """
    vocab_size = len(word_index) + 1
    embedding_matrix = np.zeros((vocab_size, embedding_dim))
    hits = 0
    misses = 0

    for word, i in word_index.items():
        embedding_vector = embeddings_dict.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector
            hits += 1
        else:
            # OOV: initialize randomly
            embedding_matrix[i] = np.random.normal(0, 0.1, embedding_dim)
            misses += 1

    coverage = (hits / max(len(word_index), 1)) * 100
    print(f"Vocabulary hits: {hits}/{len(word_index)} ({coverage:.2f}% coverage, {misses} OOV words)")
    return embedding_matrix, coverage


if __name__ == "__main__":
    embeddings = load_glove_embeddings()
    word_idx = {"happy": 1, "sad": 2, "unknownword123": 3}
    mat, cov = create_embedding_matrix(word_idx, embeddings)
    print("Matrix shape:", mat.shape)
