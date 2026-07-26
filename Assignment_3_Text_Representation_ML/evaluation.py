import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)

sns.set_theme(style="whitegrid")
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def evaluate_predictions(y_true, y_pred, y_probs=None, label="Model") -> dict:
    """Compute and print a full set of classification metrics."""
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_true, y_pred, average="macro", zero_division=0)

    auc = None
    if y_probs is not None:
        try:
            auc = roc_auc_score(y_true, y_probs)
        except Exception:
            pass

    print(f"\n[{label}]")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  F1 (macro): {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    if auc is not None:
        print(f"  ROC-AUC   : {auc:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "accuracy": acc,
        "f1_macro": f1,
        "precision": prec,
        "recall": rec,
        "roc_auc": auc,
        "label": label,
    }


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix",
                          save_path=None, class_names=None):
    """Plot and save a colour-coded confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names or "auto",
                yticklabels=class_names or "auto")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_probs, title="ROC Curve", save_path=None):
    """Plot ROC curve for a binary classifier."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(results: dict, save_path=None):
    """
    Bar chart comparing Accuracy and F1 across all models.
    """
    labels   = list(results.keys())
    accs     = [results[k]["accuracy"] for k in labels]
    f1s      = [results[k]["f1_macro"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color="#4C72B0", alpha=0.9)
    bars2 = ax.bar(x + width/2, f1s,  width, label="F1 (macro)", color="#DD8452", alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=9)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison: Accuracy vs F1 Score", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_vectorizer_comparison(summary_df: pd.DataFrame, save_path=None):
    """Bar chart comparing vocabulary sizes across vectorizers."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].barh(summary_df["Vectorizer"], summary_df["Vocab Size"],
                 color=PALETTE[:len(summary_df)])
    axes[0].set_xlabel("Vocabulary Size")
    axes[0].set_title("Vocabulary Size by Vectorizer", fontweight="bold")

    axes[1].barh(summary_df["Vectorizer"], summary_df["Sparsity (%)"],
                 color=PALETTE[:len(summary_df)])
    axes[1].set_xlabel("Sparsity (%)")
    axes[1].set_title("Matrix Sparsity by Vectorizer", fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    print("Evaluation module loaded.")
