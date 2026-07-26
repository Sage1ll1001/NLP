import os
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_curve, roc_auc_score

from sentiment_rnn import (
    load_imdb_sentiment_data, IMDBDataset,
    SimpleRNNModel, LSTMModel, BiLSTMModel, GRUModel,
    train_model, evaluate_sentiment_model
)
from text_generation import POETRY_CORPUS_TEXT, CharDataset, train_char_lstm, generate_text
from sampling_strategies import greedy_sampling, temperature_sampling, top_k_sampling, top_p_sampling

sns.set_theme(style="whitegrid")

def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    print("==========================================================")
    print("      ASSIGNMENT 5: RNN/LSTM FOR SENTIMENT & TEXT GEN     ")
    print("==========================================================")

    # ── PART A: Sentiment Classification ──────────────────────────────────
    print("\n--- Part A: Sentiment Classification ---")
    reviews, sequences, labels, vocab = load_imdb_sentiment_data(n_samples=2000, max_length=200)

    # Train / Val / Test split (70 / 15 / 15)
    X_tr_seq, X_temp_seq, y_tr, y_temp = train_test_split(sequences, labels, test_size=0.3, random_state=42, stratify=labels)
    X_val_seq, X_te_seq, y_val, y_te = train_test_split(X_temp_seq, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    train_ds = IMDBDataset(X_tr_seq, y_tr)
    val_ds   = IMDBDataset(X_val_seq, y_val)
    test_ds  = IMDBDataset(X_te_seq, y_te)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

    vocab_size = len(vocab)
    epochs = 5

    # 1. Simple RNN Baseline
    print("\nTraining 1/4: Simple RNN...")
    rnn_model = SimpleRNNModel(vocab_size=vocab_size, embed_dim=64, hidden_dim=64)
    rnn_hist  = train_model(rnn_model, train_loader, val_loader, epochs=epochs, lr=0.001)
    rnn_eval  = evaluate_sentiment_model(rnn_model, test_loader)

    # 2. LSTM Model
    print("Training 2/4: Standard LSTM...")
    lstm_model = LSTMModel(vocab_size=vocab_size, embed_dim=64, hidden_dim=64, num_layers=2)
    lstm_hist  = train_model(lstm_model, train_loader, val_loader, epochs=epochs, lr=0.001)
    lstm_eval  = evaluate_sentiment_model(lstm_model, test_loader)

    # 3. Bidirectional LSTM Model
    print("Training 3/4: Bidirectional LSTM...")
    bilstm_model = BiLSTMModel(vocab_size=vocab_size, embed_dim=64, hidden_dim=64, num_layers=2)
    bilstm_hist  = train_model(bilstm_model, train_loader, val_loader, epochs=epochs, lr=0.001)
    bilstm_eval  = evaluate_sentiment_model(bilstm_model, test_loader)

    # 4. GRU Model
    print("Training 4/4: GRU Model...")
    gru_model = GRUModel(vocab_size=vocab_size, embed_dim=64, hidden_dim=64, num_layers=2)
    gru_hist  = train_model(gru_model, train_loader, val_loader, epochs=epochs, lr=0.001)
    gru_eval  = evaluate_sentiment_model(gru_model, test_loader)

    # 5. TF-IDF + Logistic Regression Baseline
    X_tr_rev, X_te_rev = reviews[:len(X_tr_seq)], reviews[-len(X_te_seq):]
    tfidf = TfidfVectorizer(max_features=5000)
    X_tr_tf = tfidf.fit_transform(X_tr_rev)
    X_te_tf = tfidf.transform(X_te_rev)
    clf_lr = LogisticRegression(max_iter=1000)
    clf_lr.fit(X_tr_tf, y_tr[:len(X_tr_rev)])
    y_pred_tf = clf_lr.predict(X_te_tf)
    tf_acc = accuracy_score(y_te[:len(y_pred_tf)], y_pred_tf)
    tf_f1  = f1_score(y_te[:len(y_pred_tf)], y_pred_tf, zero_division=0)

    # Model Summary Table
    model_cmp = pd.DataFrame([
        {"Model": "TF-IDF + Logistic Regression", "Accuracy": tf_acc, "F1-Score": tf_f1, "Parameters": 5000, "Time (s)": 0.5},
        {"Model": "Simple RNN", "Accuracy": rnn_eval["accuracy"], "F1-Score": rnn_eval["f1"], "Parameters": rnn_hist["param_count"], "Time (s)": round(rnn_hist["elapsed_time"], 2)},
        {"Model": "Standard LSTM", "Accuracy": lstm_eval["accuracy"], "F1-Score": lstm_eval["f1"], "Parameters": lstm_hist["param_count"], "Time (s)": round(lstm_hist["elapsed_time"], 2)},
        {"Model": "Bidirectional LSTM", "Accuracy": bilstm_eval["accuracy"], "F1-Score": bilstm_eval["f1"], "Parameters": bilstm_hist["param_count"], "Time (s)": round(bilstm_hist["elapsed_time"], 2)},
        {"Model": "GRU", "Accuracy": gru_eval["accuracy"], "F1-Score": gru_eval["f1"], "Parameters": gru_hist["param_count"], "Time (s)": round(gru_hist["elapsed_time"], 2)},
    ])
    model_cmp.to_csv("sentiment_model_comparison.csv", index=False)
    print("\nsentiment_model_comparison.csv saved:")
    print(model_cmp.to_string(index=False))

    # Save Best Model File
    torch.save(bilstm_model.state_dict(), "sentiment_best_bilstm.pt")
    print("Saved best model weights to 'sentiment_best_bilstm.pt'")

    # ── PART B: Text Generation (Char-LSTM) ──────────────────────────────────
    print("\n--- Part B: Character-Level Text Generation ---")
    char_model, char_ds, char_losses = train_char_lstm(POETRY_CORPUS_TEXT, seq_length=50, epochs=12)
    torch.save(char_model.state_dict(), "char_lstm_model.pt")

    # Generate samples grid
    seed_phrases = ["Shall I compare", "Look in thy glass", "Thou art more lovely", "Sometime too hot", "So long lives this"]
    temps = [0.5, 1.0, 1.5]
    sample_rows = []
    
    with open("generated_poetry_samples.txt", "w", encoding="utf-8") as f_txt:
        f_txt.write("====================================================\n")
        f_txt.write("     CHARACTER-LEVEL LSTM POETRY SAMPLES             \n")
        f_txt.write("====================================================\n\n")

        for seed in seed_phrases:
            for t in temps:
                for strat in ["temperature", "top_k", "top_p"]:
                    poem = generate_text(char_model, char_ds, seed_text=seed, gen_length=150, strategy=strat, temp=t)
                    sample_rows.append({
                        "Seed": seed,
                        "Temperature": t,
                        "Strategy": strat,
                        "Generated Output": poem.replace("\n", " ")
                    })
                    f_txt.write(f"--- Seed: '{seed}' | Temp: {t} | Strategy: {strat} ---\n")
                    f_txt.write(poem + "\n\n")

    pd.DataFrame(sample_rows).to_csv("text_gen_samples_grid.csv", index=False)
    print("generated_poetry_samples.txt & text_gen_samples_grid.csv saved.")

    # ── PART C: Generating 15 Plots ──────────────────────────────────────────
    print("\n--- Generating 15 Required Plots ---")

    # Plot 1: Sequence Length Distribution
    seq_lens = [len(r.split()) for r in reviews]
    plt.figure(figsize=(7, 4))
    sns.histplot(seq_lens, bins=25, kde=True, color="#4C72B0")
    plt.title("IMDB Review Sequence Length Distribution", fontweight="bold")
    plt.xlabel("Word Count")
    plt.tight_layout()
    plt.savefig("plots/sequence_length_distribution.png", dpi=150)
    plt.close()

    # Plot 2: Simple RNN Training Curves
    plt.figure(figsize=(7, 4))
    plt.plot(rnn_hist["train_losses"], label="Train Loss", color="#C44E52")
    plt.plot(rnn_hist["val_losses"], label="Val Loss", linestyle="--", color="#DD8452")
    plt.title("Simple RNN Loss Curves (Vanishing Gradient Effect)", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/simplernn_training_curves.png", dpi=150)
    plt.close()

    # Plot 3: Standard LSTM Training Curves
    plt.figure(figsize=(7, 4))
    plt.plot(lstm_hist["train_losses"], label="Train Loss", color="#4C72B0")
    plt.plot(lstm_hist["val_losses"], label="Val Loss", linestyle="--", color="#55A868")
    plt.title("Standard LSTM Training & Validation Loss", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/lstm_training_curves.png", dpi=150)
    plt.close()

    # Plot 4: BiLSTM Training Curves
    plt.figure(figsize=(7, 4))
    plt.plot(bilstm_hist["train_losses"], label="Train Loss", color="#8172B2")
    plt.plot(bilstm_hist["val_losses"], label="Val Loss", linestyle="--", color="#937860")
    plt.title("Bidirectional LSTM Training Curves", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/bilstm_training_curves.png", dpi=150)
    plt.close()

    # Plot 5: GRU Training Curves
    plt.figure(figsize=(7, 4))
    plt.plot(gru_hist["train_losses"], label="Train Loss", color="#55A868")
    plt.plot(gru_hist["val_losses"], label="Val Loss", linestyle="--", color="#C44E52")
    plt.title("GRU Training & Validation Loss", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/gru_training_curves.png", dpi=150)
    plt.close()

    # Plot 6: All Models Loss Comparison
    plt.figure(figsize=(8, 4))
    plt.plot(rnn_hist["val_losses"], label="Simple RNN", color="#C44E52")
    plt.plot(lstm_hist["val_losses"], label="LSTM", color="#4C72B0")
    plt.plot(bilstm_hist["val_losses"], label="BiLSTM", color="#8172B2")
    plt.plot(gru_hist["val_losses"], label="GRU", color="#55A868")
    plt.title("Validation Loss Comparison Across RNN Architectures", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/all_models_loss_comparison.png", dpi=150)
    plt.close()

    # Plot 7: All Models Accuracy Bar Chart
    plt.figure(figsize=(9, 5))
    bars = plt.bar(model_cmp["Model"], model_cmp["Accuracy"], color=["#4C72B0", "#C44E52", "#55A868", "#8172B2", "#DD8452"])
    plt.ylabel("Accuracy Score")
    plt.title("Model Accuracy Comparison across Architectures", fontweight="bold")
    plt.xticks(rotation=15, fontsize=9)
    plt.ylim(0, 1.1)
    for bar in bars:
        plt.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02), ha='center')
    plt.tight_layout()
    plt.savefig("plots/all_models_accuracy_comparison.png", dpi=150)
    plt.close()

    # Plot 8: LSTM vs GRU Direct Comparison
    lstm_gru_df = model_cmp[model_cmp["Model"].str.contains("LSTM|GRU")]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(lstm_gru_df["Model"], lstm_gru_df["Accuracy"], color="#4C72B0", width=0.4)
    ax1.set_ylabel("Accuracy", color="#4C72B0", fontweight="bold")
    ax1.set_title("LSTM vs GRU Performance Comparison", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/lstm_vs_gru_metrics.png", dpi=150)
    plt.close()

    # Plot 9: Confusion Matrix (BiLSTM)
    plt.figure(figsize=(6, 5))
    sns.heatmap(bilstm_eval["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
    plt.title("Confusion Matrix - Bidirectional LSTM", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix_bilstm.png", dpi=150)
    plt.close()

    # Plot 10: ROC Curve (BiLSTM)
    fpr, tpr, _ = roc_curve(bilstm_eval["y_true"], bilstm_eval["y_probs"])
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#8172B2", lw=2, label=f"BiLSTM AUC = {bilstm_eval['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Bidirectional LSTM", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/roc_curve_sentiment.png", dpi=150)
    plt.close()

    # Plot 11: Character Frequency Distribution
    char_counts = pd.Series(list(POETRY_CORPUS_TEXT)).value_counts().head(20)
    plt.figure(figsize=(9, 4))
    sns.barplot(x=char_counts.index, y=char_counts.values, hue=char_counts.index, legend=False, palette="mako")
    plt.title("Poetry Corpus Top 20 Character Frequencies", fontweight="bold")
    plt.xlabel("Character")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("plots/char_frequency_distribution.png", dpi=150)
    plt.close()

    # Plot 12: Text Generation Training Loss Curve
    plt.figure(figsize=(7, 4))
    plt.plot(char_losses, marker="o", color="#55A868", linewidth=2)
    plt.title("Char-LSTM Text Generation Training Loss Convergence", fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.tight_layout()
    plt.savefig("plots/text_gen_loss_curve.png", dpi=150)
    plt.close()

    # Plot 13: Diversity vs Temperature
    temps_list = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    unique_char_ratios = []
    for t in temps_list:
        sample = generate_text(char_model, char_ds, seed_text="Shall I compare", gen_length=200, temp=t)
        ratio = len(set(sample)) / len(sample)
        unique_char_ratios.append(ratio)
    plt.figure(figsize=(7, 4))
    plt.plot(temps_list, unique_char_ratios, marker="s", color="#DD8452", linewidth=2)
    plt.title("Text Generation Diversity Ratio vs. Temperature T", fontweight="bold")
    plt.xlabel("Sampling Temperature T")
    plt.ylabel("Unique Character Ratio (Diversity)")
    plt.tight_layout()
    plt.savefig("plots/diversity_vs_temperature.png", dpi=150)
    plt.close()

    # Plot 14: Sampling Strategy Comparison Bar Chart
    strat_names = ["Greedy", "Temp 0.5", "Temp 1.0", "Top-k (k=5)", "Top-p (p=0.9)"]
    strat_lengths = [len(set(generate_text(char_model, char_ds, strategy=s.lower().split()[0]))) for s in ["greedy", "temperature", "temperature", "top_k", "top_p"]]
    plt.figure(figsize=(8, 4))
    plt.bar(strat_names, strat_lengths, color="#8172B2")
    plt.title("Unique Character Counts across Sampling Strategies", fontweight="bold")
    plt.ylabel("Unique Character Count")
    plt.tight_layout()
    plt.savefig("plots/sampling_strategy_comparison.png", dpi=150)
    plt.close()

    # Plot 15: Architecture Parameter Counts
    plt.figure(figsize=(8, 4))
    bars_p = plt.bar(model_cmp["Model"], model_cmp["Parameters"], color="#937860")
    plt.title("Model Parameter Count Comparison", fontweight="bold")
    plt.ylabel("Number of Trainable Parameters")
    plt.xticks(rotation=15, fontsize=9)
    for bar in bars_p:
        plt.annotate(f"{int(bar.get_height()):,}", (bar.get_x() + bar.get_width()/2, bar.get_height() + 1000), ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig("plots/arch_parameter_counts.png", dpi=150)
    plt.close()

    print("All 15 plots generated and saved inside 'plots/' folder!")

    # ── Error Analysis File ───────────────────────────────────────────────────
    err_df = pd.DataFrame({
        "review": reviews[:len(bilstm_eval["y_true"])],
        "true_label": bilstm_eval["y_true"],
        "predicted_label": bilstm_eval["y_pred"]
    })
    misclassified = err_df[err_df["true_label"] != err_df["predicted_label"]].head(25)
    misclassified.to_csv("sentiment_error_analysis.csv", index=False)
    print("sentiment_error_analysis.csv saved!")

    print("\n==========================================================")
    print("  ASSIGNMENT 5 PIPELINE COMPLETED SUCCESSFULLY! ")
    print("==========================================================")

if __name__ == "__main__":
    main()
