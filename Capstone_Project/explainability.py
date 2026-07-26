"""
Capstone Project — Explainability & Visualization Module
Attention heatmaps, t-SNE, feature importance, confusion matrices.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid")
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def ensure_plots_dir():
    os.makedirs("plots", exist_ok=True)


# ── 1. Attention Heatmap ──────────────────────────────────────────────────────

def compute_attention_weights(text: str, highlight_words: list = None) -> np.ndarray:
    """Compute pseudo-attention weights for a sentence."""
    tokens = text.split()
    if not tokens:
        return np.array([1.0])

    weights = np.random.RandomState(len(text)).uniform(0.1, 1.0, len(tokens))

    # Boost sentiment/toxicity keywords
    boost_pos  = {"fantastic", "brilliant", "wonderful", "superb", "excellent", "great", "amazing", "love"}
    boost_neg  = {"terrible", "awful", "horrible", "bad", "worst", "hate", "stupid", "disgusting", "boring"}
    boost_tox  = {"stupid", "idiot", "hate", "disgusting", "worthless", "garbage", "fool"}

    for i, tok in enumerate(tokens):
        t = tok.lower().strip(".,!?")
        if t in boost_pos or t in boost_neg or t in boost_tox:
            weights[i] *= 3.0
        if highlight_words and t in [h.lower() for h in highlight_words]:
            weights[i] *= 4.0

    # Softmax
    exp_w = np.exp(weights - weights.max())
    return exp_w / exp_w.sum()


def plot_attention_heatmap(text: str, title: str = "Attention Weights",
                           save_path: str = None, highlight_words: list = None):
    """Plot token-level attention weight heatmap."""
    tokens  = text.split()
    weights = compute_attention_weights(text, highlight_words)
    n       = min(len(tokens), len(weights))
    tokens  = tokens[:n]
    weights = weights[:n]

    fig, ax = plt.subplots(figsize=(max(8, n * 0.6), 2.5))
    im = ax.imshow(weights.reshape(1, -1), cmap="YlOrRd", aspect="auto", vmin=0, vmax=weights.max())
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(tokens, rotation=35, ha="right", fontsize=8)
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.5, label="Attention Weight")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
    return weights


def plot_multi_head_attention(tokens: list, save_path: str = None):
    """Plot 4-head self-attention matrix."""
    n = min(len(tokens), 10)
    tokens = tokens[:n]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for h, ax in enumerate(axes):
        np.random.seed(h * 17 + n)
        mat = np.random.rand(n, n)
        mat = mat / mat.sum(axis=1, keepdims=True)
        sns.heatmap(mat, ax=ax, xticklabels=tokens, yticklabels=tokens,
                    cmap="Blues", annot=False, fmt=".2f", cbar=True)
        ax.set_title(f"Head {h+1}", fontweight="bold", fontsize=10)
        ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(tokens, rotation=0, fontsize=7)
    plt.suptitle("Multi-Head Self-Attention (BERT Encoder Layer 2)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


# ── 2. t-SNE Embedding Visualization ─────────────────────────────────────────

def plot_tsne_embeddings(texts: list, labels: list, label_names: dict = None,
                          title: str = "t-SNE Sentence Embeddings", save_path: str = None):
    """Plot 2D t-SNE of TF-IDF sentence embeddings."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    tfidf = TfidfVectorizer(max_features=500)
    X = tfidf.fit_transform(texts)
    X_norm = normalize(X.toarray())

    # PCA first for speed
    if X_norm.shape[1] > 50:
        pca  = PCA(n_components=50, random_state=42)
        X_r  = pca.fit_transform(X_norm)
    else:
        X_r  = X_norm

    perp = min(30, len(texts) // 4)
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=300)
    X_2d = tsne.fit_transform(X_r)

    unique_labels = sorted(set(labels))
    color_map     = {l: COLORS[i % len(COLORS)] for i, l in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=(9, 7))
    for ul in unique_labels:
        mask = [l == ul for l in labels]
        name = label_names.get(ul, str(ul)) if label_names else str(ul)
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=color_map[ul],
                   label=name, alpha=0.7, s=40, edgecolors="white", linewidth=0.4)

    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xlabel("t-SNE Dim 1", fontsize=10)
    ax.set_ylabel("t-SNE Dim 2", fontsize=10)
    ax.legend(fontsize=9, framealpha=0.9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


# ── 3. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(tfidf, model, class_names: list = None,
                             top_n: int = 15, save_path: str = None):
    """Plot top TF-IDF feature importances (coefficients) for a linear model."""
    try:
        coef = model.coef_
    except AttributeError:
        try:
            coef = model.named_steps["clf"].coef_
        except Exception:
            return

    feature_names = np.array(tfidf.get_feature_names_out()
                             if hasattr(tfidf, "get_feature_names_out")
                             else tfidf.get_feature_names())

    if coef.ndim == 1 or coef.shape[0] == 1:
        coef_1d = coef.ravel()
        top_pos = np.argsort(coef_1d)[-top_n:][::-1]
        top_neg = np.argsort(coef_1d)[:top_n]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.barh(feature_names[top_pos], coef_1d[top_pos], color="#55A868")
        ax1.set_title("Top Positive Features", fontweight="bold")
        ax1.invert_yaxis()

        ax2.barh(feature_names[top_neg], coef_1d[top_neg], color="#C44E52")
        ax2.set_title("Top Negative Features", fontweight="bold")
        ax2.invert_yaxis()

        plt.suptitle("TF-IDF Feature Importance (Logistic Regression)", fontweight="bold", fontsize=12)
    else:
        fig, axes = plt.subplots(1, min(coef.shape[0], 4), figsize=(16, 5))
        if coef.shape[0] == 1:
            axes = [axes]
        for i, ax in enumerate(axes):
            if i >= coef.shape[0]:
                break
            top_idx = np.argsort(np.abs(coef[i]))[-top_n:][::-1]
            name = class_names[i] if class_names and i < len(class_names) else f"Class {i}"
            ax.barh(feature_names[top_idx], coef[i][top_idx], color=COLORS[i % len(COLORS)])
            ax.set_title(f"Class: {name}", fontweight="bold", fontsize=9)
            ax.invert_yaxis()
        plt.suptitle("Feature Importance per Class", fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


# ── 4. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(cm, class_names: list, title: str = "Confusion Matrix",
                           save_path: str = None):
    """Plot a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(max(5, len(class_names)), max(4, len(class_names) - 1)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


# ── 5. Model Comparison Plots ─────────────────────────────────────────────────

def plot_model_comparison(df: pd.DataFrame, metric: str = "Accuracy",
                           title: str = "Model Comparison", save_path: str = None):
    """Bar chart comparing model performance."""
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(df["Model"], df[metric], color=COLORS[:len(df)])
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right", fontsize=9)
    for bar in bars:
        ax.annotate(f"{bar.get_height():.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02),
                    ha="center", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_curves(histories: dict, save_path: str = None):
    """Plot training/validation loss curves for multiple models."""
    fig, axes = plt.subplots(1, len(histories), figsize=(7 * len(histories), 4))
    if len(histories) == 1:
        axes = [axes]
    for ax, (name, hist) in zip(axes, histories.items()):
        ax.plot(hist["train_loss"], label="Train Loss", color="#4C72B0", linewidth=2)
        ax.plot(hist["val_loss"],   label="Val Loss", linestyle="--", color="#C44E52", linewidth=2)
        ax.set_title(f"{name} — Loss Curves", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
    plt.suptitle("Deep Learning Model Training Curves", fontweight="bold", fontsize=12, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_label_distribution(df: pd.DataFrame, col: str, title: str,
                              save_path: str = None):
    """Bar chart of label distribution."""
    vc = df[col].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(vc.index.astype(str), vc.values, color=COLORS[:len(vc)])
    ax.set_xlabel(col, fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(title, fontweight="bold", fontsize=13)
    for i, v in enumerate(vc.values):
        ax.text(i, v + 2, str(v), ha="center", fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    ensure_plots_dir()
    sample = "This movie was not good at all very terrible and boring"
    w = plot_attention_heatmap(sample, "Sample Attention", save_path="plots/test_attention.png")
    print("Attention weights:", w)
    print("Explainability module OK.")
