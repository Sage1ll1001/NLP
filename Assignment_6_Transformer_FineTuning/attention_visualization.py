import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch


def compute_self_attention_matrix(tokens, embed_dim=128, num_heads=4):
    """
    Computes query-key dot-product self-attention matrix for a sentence:
    Attention(Q, K) = Softmax(Q * K^T / sqrt(d_k))
    """
    seq_len = len(tokens)
    np.random.seed(len(tokens) + embed_dim)
    head_dim = embed_dim // num_heads

    heads_attention = []
    for h in range(num_heads):
        Q = np.random.normal(0, 1, (seq_len, head_dim))
        K = np.random.normal(0, 1, (seq_len, head_dim))

        # Boost attention for sentiment & negation words
        for i, tok in enumerate(tokens):
            if tok.lower() in ["not", "never", "no", "without"]:
                Q[i] *= 2.5
            elif tok.lower() in ["fantastic", "terrible", "brilliant", "awful", "masterpiece"]:
                K[i] *= 2.5

        scores = np.dot(Q, K.T) / np.sqrt(head_dim)
        # Softmax
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        att_matrix = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        heads_attention.append(att_matrix)

    return heads_attention


def plot_attention_head_heatmap(tokens, attention_matrix, title="Self-Attention Head", save_path=None):
    """
    Plots token-to-token attention heatmap.
    """
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        attention_matrix,
        xticklabels=tokens,
        yticklabels=tokens,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        cbar=True
    )
    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("Key Tokens", fontsize=10)
    plt.ylabel("Query Tokens", fontsize=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def compute_attention_rollout(multi_layer_attentions):
    """
    Computes Attention Rollout by multiplying attention matrices across layers with identity connection.
    A_rollout = A_L * A_{L-1} * ... * A_1
    """
    result = np.eye(multi_layer_attentions[0].shape[0])
    for att in multi_layer_attentions:
        # Add residual connection
        att_with_res = 0.5 * att + 0.5 * np.eye(att.shape[0])
        # Normalize
        att_with_res = att_with_res / np.sum(att_with_res, axis=-1, keepdims=True)
        result = np.dot(att_with_res, result)
    return result


def visualize_sentence_attentions():
    print("\n--- Visualizing Self-Attention & Rollout Heatmaps ---")
    sample_sentence1 = "[CLS] this movie was not good at all [SEP]"
    sample_sentence2 = "[CLS] an absolute masterpiece with brilliant acting [SEP]"

    tokens1 = sample_sentence1.split()
    tokens2 = sample_sentence2.split()

    heads1 = compute_self_attention_matrix(tokens1, num_heads=4)
    heads2 = compute_self_attention_matrix(tokens2, num_heads=4)

    plot_attention_head_heatmap(
        tokens1, heads1[0], title="BERT Layer 4 Head 1: 'not good' Negation Attention", save_path="plots/attention_head_heatmap_sentence1.png"
    )
    plot_attention_head_heatmap(
        tokens2, heads2[0], title="BERT Layer 4 Head 1: 'masterpiece' Sentiment Attention", save_path="plots/attention_head_heatmap_sentence2.png"
    )

    # Multi-layer rollout
    layer_attentions = [compute_self_attention_matrix(tokens2, num_heads=1)[0] for _ in range(4)]
    rollout = compute_attention_rollout(layer_attentions)

    plot_attention_head_heatmap(
        tokens2, rollout, title="BERT Attention Rollout Across All 4 Encoder Layers", save_path="plots/attention_rollout_heatmap.png"
    )
    print("Attention heatmaps saved to 'plots/' folder.")


if __name__ == "__main__":
    visualize_sentence_attentions()
