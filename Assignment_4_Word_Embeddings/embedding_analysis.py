import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity


def plot_tsne_embeddings(embeddings_dict, words_by_category: dict, save_path="plots/tsne_embeddings.png"):
    """
    Plot t-SNE 2D visualization of word embeddings grouped by semantic category.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    all_words = []
    labels = []
    vectors = []

    for cat, words in words_by_category.items():
        for w in words:
            if w in embeddings_dict:
                all_words.append(w)
                labels.append(cat)
                vectors.append(embeddings_dict[w])

    if len(vectors) < 5:
        print("Not enough vectors found for t-SNE visualization.")
        return

    X = np.array(vectors)
    perplexity = min(30, max(2, len(X) - 1))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    X_2d = tsne.fit_transform(X)

    df_tsne = pd.DataFrame({
        "x": X_2d[:, 0],
        "y": X_2d[:, 1],
        "word": all_words,
        "category": labels
    })

    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df_tsne, x="x", y="y", hue="category", style="category", s=120, palette="tab10")

    for i, row in df_tsne.iterrows():
        plt.annotate(row["word"], (row["x"] + 0.5, row["y"] + 0.5), fontsize=9)

    plt.title("t-SNE 2D Word Embedding Visualization by Category", fontsize=14, fontweight="bold")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"t-SNE plot saved to {save_path}")


def compute_emotion_centroids(X_embeddings, y_labels):
    """
    Compute average embedding vector (centroid) for each emotion class.
    Returns dict mapping class_name -> centroid_vector.
    """
    centroids = {}
    unique_labels = np.unique(y_labels)

    for label in unique_labels:
        idx = np.where(y_labels == label)[0]
        label_vectors = X_embeddings[idx]
        centroid = np.mean(label_vectors, axis=0)
        centroids[label] = centroid

    return centroids


def plot_emotion_similarity_heatmap(centroids: dict, save_path="plots/emotion_similarity_matrix.png"):
    """
    Compute pairwise cosine similarity matrix between emotion centroids and plot heatmap.
    """
    labels = list(centroids.keys())
    matrix = np.array([centroids[l] for l in labels])
    sim_matrix = cosine_similarity(matrix)

    plt.figure(figsize=(8, 6))
    sns.heatmap(sim_matrix, xticklabels=labels, yticklabels=labels, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title("Emotion Centroid Cosine Similarity Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Emotion similarity heatmap saved to {save_path}")


def perform_embedding_arithmetic(embeddings_dict):
    """
    Demonstrates word vector arithmetic (e.g. king - man + woman = queen).
    """
    results = []
    triplets = [
        ("king", "man", "woman"),
        ("happy", "joy", "sadness"),
        ("doctor", "hospital", "clinic"),
        ("good", "bad", "terrible")
    ]

    vocab_words = list(embeddings_dict.keys())
    vocab_matrix = np.array([embeddings_dict[w] for w in vocab_words])

    for pos1, neg1, pos2 in triplets:
        if pos1 in embeddings_dict and neg1 in embeddings_dict and pos2 in embeddings_dict:
            target_vec = embeddings_dict[pos1] - embeddings_dict[neg1] + embeddings_dict[pos2]
            target_vec = target_vec.reshape(1, -1)
            sims = cosine_similarity(target_vec, vocab_matrix)[0]

            top_indices = sims.argsort()[::-1]
            # filter out input words
            top_words = [vocab_words[i] for i in top_indices if vocab_words[i] not in [pos1, neg1, pos2]][:3]

            results.append({
                "Formula": f"{pos1} - {neg1} + {pos2}",
                "Closest Words": ", ".join(top_words)
            })

    return pd.DataFrame(results)


if __name__ == "__main__":
    from glove_loader import load_glove_embeddings
    emb = load_glove_embeddings()
    cats = {
        "positive": ["happy", "joy", "love", "good", "great", "excellent"],
        "negative": ["sad", "angry", "fear", "bad", "terrible", "awful"],
        "medical": ["doctor", "hospital", "clinic", "medicine", "nurse"],
        "royalty": ["king", "queen", "prince", "princess", "man", "woman"]
    }
    plot_tsne_embeddings(emb, cats)
    print(perform_embedding_arithmetic(emb))
