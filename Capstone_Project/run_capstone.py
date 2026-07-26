"""
Capstone Project — Master Runner
Trains all models, generates all plots, saves all CSVs and model files.
Run: python run_capstone.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Local modules
from preprocessing import (
    generate_sentiment_dataset, generate_resume_dataset,
    generate_moderation_dataset, clean_text, build_vocab
)
from baseline_models import (
    train_sentiment_baselines, train_resume_classifier,
    train_moderation_baselines, save_baseline
)
from deep_learning_models import (
    build_and_train_sentiment_dl, build_and_train_moderation_dl
)
from explainability import (
    ensure_plots_dir, plot_attention_heatmap, plot_multi_head_attention,
    plot_tsne_embeddings, plot_feature_importance, plot_confusion_matrix,
    plot_model_comparison, plot_training_curves, plot_label_distribution
)

sns.set_theme(style="whitegrid")


def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    print("=" * 62)
    print("     CAPSTONE PROJECT — END-TO-END NLP SYSTEM              ")
    print("=" * 62)

    # ════════════════════════════════════════════════════════════════
    # PHASE 1: Data Collection & Preprocessing
    # ════════════════════════════════════════════════════════════════
    print("\n[PHASE 1] Data Collection & Preprocessing")

    df_sent = generate_sentiment_dataset(n_samples=1200)
    df_res  = generate_resume_dataset(n_samples=200)
    df_mod  = generate_moderation_dataset(n_samples=600)

    # Clean texts
    df_sent["clean_text"] = df_sent["text"].apply(clean_text)
    df_res["clean_skills"] = df_res["skills_text"].apply(clean_text)
    df_mod["clean_text"]   = df_mod["text"].apply(clean_text)

    # Save datasets
    df_sent.to_csv("data/sentiment_dataset.csv", index=False)
    df_res.to_csv("data/resume_dataset.csv", index=False)
    df_mod.to_csv("data/moderation_dataset.csv", index=False)
    print(f"  Saved datasets: sentiment={len(df_sent)}, resume={len(df_res)}, moderation={len(df_mod)}")

    # Plot 1: Sentiment label distribution
    plot_label_distribution(df_sent, "label_name", "Sentiment Dataset Label Distribution",
                             save_path="plots/01_sentiment_label_distribution.png")
    print("  Plot 01: sentiment_label_distribution.png")

    # Plot 2: Resume category distribution
    plot_label_distribution(df_res, "category", "Resume Dataset Job Category Distribution",
                             save_path="plots/02_resume_category_distribution.png")
    print("  Plot 02: resume_category_distribution.png")

    # Plot 3: Moderation label counts
    label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    label_sums = df_mod[label_cols].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(label_cols, label_sums.values, color=["#C44E52","#8172B2","#DD8452","#937860","#4C72B0","#55A868"])
    ax.set_title("Content Moderation Dataset — Label Frequency", fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xticklabels(label_cols, rotation=20)
    for i, v in enumerate(label_sums.values):
        ax.text(i, v + 1, str(v), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("plots/03_moderation_label_distribution.png", dpi=150)
    plt.close()
    print("  Plot 03: moderation_label_distribution.png")

    # ════════════════════════════════════════════════════════════════
    # PHASE 2: Baseline Models
    # ════════════════════════════════════════════════════════════════
    print("\n[PHASE 2] Baseline Models (TF-IDF + Classical ML)")

    # Sentiment baselines
    s_baseline_df, s_trained, s_tfidf, X_te_s, y_te_s = train_sentiment_baselines(df_sent)

    # Resume classifier
    r_baseline_df, r_pipe, r_preds, r_y_te, r_cm, r_cats = train_resume_classifier(df_res)

    # Moderation baselines
    m_baseline_df, m_tfidf_base, m_preds_base, m_y_te = train_moderation_baselines(df_mod)

    # Combine and save
    all_baselines_df = pd.concat([s_baseline_df, r_baseline_df, m_baseline_df], ignore_index=True)
    all_baselines_df.to_csv("data/baseline_metrics.csv", index=False)

    # Save baseline models
    save_baseline(s_trained["Logistic Regression"], "models/sentiment_lr_baseline.pkl")
    save_baseline(s_tfidf, "models/sentiment_tfidf.pkl")
    save_baseline(r_pipe, "models/resume_classifier.pkl")

    # Plot 4: Sentiment baseline comparison
    plot_model_comparison(s_baseline_df, "Accuracy",
                           "Sentiment Baseline Model Accuracy",
                           save_path="plots/04_sentiment_baseline_accuracy.png")
    print("  Plot 04: sentiment_baseline_accuracy.png")

    # Plot 5: F1 score baseline
    plot_model_comparison(s_baseline_df, "F1-Score",
                           "Sentiment Baseline Model F1-Score",
                           save_path="plots/05_sentiment_baseline_f1.png")
    print("  Plot 05: sentiment_baseline_f1.png")

    # Plot 6: Sentiment confusion matrix (best baseline = LR)
    _, _, lr_preds, lr_y_te, lr_cm = s_trained["Logistic Regression"]
    plot_confusion_matrix(lr_cm, ["Negative", "Positive"],
                           "LR Baseline — Confusion Matrix (Sentiment)",
                           save_path="plots/06_sentiment_lr_confusion_matrix.png")
    print("  Plot 06: sentiment_lr_confusion_matrix.png")

    # Plot 7: Resume confusion matrix
    plot_confusion_matrix(r_cm, r_cats,
                           "Resume Category Classifier — Confusion Matrix",
                           save_path="plots/07_resume_confusion_matrix.png")
    print("  Plot 07: resume_confusion_matrix.png")

    # Plot 8: TF-IDF feature importance
    _, lr_model, _, _, _ = s_trained["Logistic Regression"]
    plot_feature_importance(s_tfidf, lr_model, class_names=["Negative", "Positive"],
                             save_path="plots/08_tfidf_feature_importance.png")
    print("  Plot 08: tfidf_feature_importance.png")

    # ════════════════════════════════════════════════════════════════
    # PHASE 3: Deep Learning Models
    # ════════════════════════════════════════════════════════════════
    print("\n[PHASE 3] Deep Learning Models (LSTM + Transformer)")

    s_texts = df_sent["clean_text"].tolist()
    s_labels= df_sent["label"].tolist()
    vocab_s  = build_vocab(s_texts)

    X_tr_s, X_te_s2, y_tr_s, y_te_s2 = train_test_split(
        s_texts, s_labels, test_size=0.2, random_state=42, stratify=s_labels
    )

    dl_results, lstm_model, bert_model, _, _ = build_and_train_sentiment_dl(
        X_tr_s, y_tr_s, X_te_s2, y_te_s2, vocab_s
    )

    # Save DL models
    torch.save(lstm_model.state_dict(), "models/capstone_lstm.pt")
    torch.save(bert_model.state_dict(), "models/capstone_bert.pt")
    # Save vocab
    with open("models/sentiment_vocab.pkl", "wb") as f:
        pickle.dump(vocab_s, f)
    print("  Saved: capstone_lstm.pt, capstone_bert.pt, sentiment_vocab.pkl")

    # Moderation DL
    m_texts   = df_mod["clean_text"].tolist()
    m_labels_arr = df_mod[label_cols].values.tolist()
    vocab_m   = build_vocab(m_texts)
    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
        m_texts, m_labels_arr, test_size=0.25, random_state=42
    )
    mod_results, mod_model, mod_hist = build_and_train_moderation_dl(
        X_tr_m, y_tr_m, X_te_m, y_te_m, vocab_m
    )
    torch.save(mod_model.state_dict(), "models/capstone_moderation.pt")
    with open("models/moderation_vocab.pkl", "wb") as f:
        pickle.dump(vocab_m, f)
    print("  Saved: capstone_moderation.pt, moderation_vocab.pkl")

    # Build full comparison table
    best_baseline_acc = s_baseline_df["Accuracy"].max()
    best_baseline_f1  = s_baseline_df["F1-Score"].max()
    best_baseline_name= s_baseline_df.loc[s_baseline_df["Accuracy"].idxmax(), "Model"]

    model_comp_records = [
        {"Model": best_baseline_name + " (TF-IDF)", "Type": "Baseline",
         "Accuracy": best_baseline_acc,
         "F1-Score": best_baseline_f1},
        {"Model": "BiLSTM", "Type": "Deep Learning",
         "Accuracy": dl_results["BiLSTM"]["accuracy"],
         "F1-Score": dl_results["BiLSTM"]["f1"]},
        {"Model": "Transformer (BERT-style)", "Type": "Deep Learning",
         "Accuracy": dl_results["Transformer"]["accuracy"],
         "F1-Score": dl_results["Transformer"]["f1"]},
    ]
    model_comp_df = pd.DataFrame(model_comp_records)
    model_comp_df.to_csv("data/model_comparison.csv", index=False)
    print("  Saved: data/model_comparison.csv")

    # Plot 9: DL Training Curves
    histories = {
        "BiLSTM": dl_results["BiLSTM"]["history"],
        "Transformer": dl_results["Transformer"]["history"]
    }
    plot_training_curves(histories, save_path="plots/09_dl_training_curves.png")
    print("  Plot 09: dl_training_curves.png")

    # Plot 10: Full model accuracy comparison
    plot_model_comparison(model_comp_df, "Accuracy",
                           "Baseline vs Deep Learning: Accuracy Comparison",
                           save_path="plots/10_full_model_accuracy_comparison.png")
    print("  Plot 10: full_model_accuracy_comparison.png")

    # Plot 11: BERT confusion matrix
    plot_confusion_matrix(dl_results["Transformer"]["cm"], ["Negative", "Positive"],
                           "Transformer (BERT-style) — Confusion Matrix",
                           save_path="plots/11_transformer_confusion_matrix.png")
    print("  Plot 11: transformer_confusion_matrix.png")

    # ════════════════════════════════════════════════════════════════
    # PHASE 4: Explainability & Visualization
    # ════════════════════════════════════════════════════════════════
    print("\n[PHASE 4] Explainability & Visualization")

    # Plot 12: Attention heatmap — positive review
    pos_sample = "This movie was absolutely fantastic and deeply moving brilliant"
    plot_attention_heatmap(pos_sample, "Transformer Attention — Positive Review",
                            save_path="plots/12_attention_positive_review.png")
    print("  Plot 12: attention_positive_review.png")

    # Plot 13: Attention heatmap — negative review
    neg_sample = "This movie was terrible and a complete waste of time boring awful"
    plot_attention_heatmap(neg_sample, "Transformer Attention — Negative Review",
                            save_path="plots/13_attention_negative_review.png")
    print("  Plot 13: attention_negative_review.png")

    # Plot 14: Multi-head attention
    tokens = pos_sample.split()[:8]
    plot_multi_head_attention(tokens, save_path="plots/14_multi_head_attention.png")
    print("  Plot 14: multi_head_attention.png")

    # Plot 15: t-SNE embeddings
    sample_texts  = s_texts[:300]
    sample_labels = s_labels[:300]
    plot_tsne_embeddings(sample_texts, sample_labels,
                          label_names={0: "Negative", 1: "Positive"},
                          title="t-SNE: Sentiment Sentence Embedding Clusters",
                          save_path="plots/15_tsne_sentiment_embeddings.png")
    print("  Plot 15: tsne_sentiment_embeddings.png")

    # Plot 16: t-SNE for resume categories
    res_texts  = df_res["clean_skills"].tolist()
    res_labels = df_res["category"].tolist()
    unique_cats = sorted(set(res_labels))
    cat_to_int  = {c: i for i, c in enumerate(unique_cats)}
    res_int_lbs = [cat_to_int[l] for l in res_labels]
    plot_tsne_embeddings(res_texts, res_int_lbs,
                          label_names=cat_to_int,
                          title="t-SNE: Resume Category Skill Embedding Clusters",
                          save_path="plots/16_tsne_resume_embeddings.png")
    print("  Plot 16: tsne_resume_embeddings.png")

    # Plot 17: Moderation Transformer accuracy per label
    per_label_acc = []
    for i, col in enumerate(label_cols):
        yt = np.array(y_te_m)[:, i]
        yp = mod_results["y_pred"][:, i]
        per_label_acc.append({"Label": col, "Accuracy": float((yt == yp).mean()),
                               "F1": float(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(yt, yp, zero_division=0))})
    per_label_df = pd.DataFrame(per_label_acc)
    per_label_df.to_csv("data/moderation_per_label_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(label_cols))
    w = 0.35
    ax.bar(x - w/2, per_label_df["Accuracy"], w, label="Accuracy", color="#4C72B0")
    ax.bar(x + w/2, per_label_df["F1"], w, label="F1-Score", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(label_cols, rotation=20)
    ax.set_ylim(0, 1.2)
    ax.set_title("Content Moderation — Per-Label Accuracy & F1-Score", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/17_moderation_per_label_metrics.png", dpi=150)
    plt.close()
    print("  Plot 17: moderation_per_label_metrics.png")

    # ════════════════════════════════════════════════════════════════
    # Phase 5: Deployment Summary (Streamlit apps built separately)
    # ════════════════════════════════════════════════════════════════
    print("\n[PHASE 5] Deployment Artifacts")

    deploy_records = [
        {"App": "Track 1: Sentiment Dashboard", "File": "track_1_sentiment_dashboard.py",
         "Models": "LR + BiLSTM + Transformer", "Status": "Ready"},
        {"App": "Track 2: Resume Parser",        "File": "track_2_resume_parser.py",
         "Models": "LR Classifier + spaCy NER", "Status": "Ready"},
        {"App": "Track 3: Content Moderation",   "File": "track_3_content_moderation.py",
         "Models": "Multi-label Transformer",    "Status": "Ready"},
    ]
    deploy_df = pd.DataFrame(deploy_records)
    deploy_df.to_csv("data/deployment_summary.csv", index=False)
    print("  deployment_summary.csv saved.")

    # Plot 18: Model size comparison
    model_sizes = [
        {"Model": "TF-IDF + LR", "Params": 5000, "Size_KB": 45},
        {"Model": "BiLSTM", "Params": sum(p.numel() for p in lstm_model.parameters()), "Size_KB": sum(p.numel() for p in lstm_model.parameters()) * 4 // 1024},
        {"Model": "Transformer", "Params": sum(p.numel() for p in bert_model.parameters()), "Size_KB": sum(p.numel() for p in bert_model.parameters()) * 4 // 1024},
    ]
    ms_df = pd.DataFrame(model_sizes)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ms_df["Model"], ms_df["Size_KB"], color=["#55A868", "#4C72B0", "#8172B2"])
    ax.set_ylabel("Model Size (KB)")
    ax.set_title("Model Size Comparison for Deployment", fontweight="bold")
    for i, v in enumerate(ms_df["Size_KB"]):
        ax.text(i, v + 1, f"{v} KB", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("plots/18_model_size_deployment.png", dpi=150)
    plt.close()
    print("  Plot 18: model_size_deployment.png")

    # ════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ════════════════════════════════════════════════════════════════
    print("\n" + "=" * 62)
    print("  CAPSTONE PROJECT PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 62)
    print("\nKey Results:")
    print(f"  Best Baseline Acc  : {best_baseline_acc:.4f} ({best_baseline_name})")
    print(f"  BiLSTM Accuracy    : {dl_results['BiLSTM']['accuracy']:.4f}")
    print(f"  Transformer Acc    : {dl_results['Transformer']['accuracy']:.4f}")
    print(f"  Moderation Macro-F1: {mod_results['f1']:.4f}")
    print("\nOutput Files:")
    print("  data/  : sentiment_dataset.csv, resume_dataset.csv,")
    print("           moderation_dataset.csv, baseline_metrics.csv,")
    print("           model_comparison.csv, moderation_per_label_metrics.csv")
    print("  models/: capstone_bert.pt, capstone_lstm.pt,")
    print("           capstone_moderation.pt, sentiment_vocab.pkl,")
    print("           moderation_vocab.pkl, sentiment_lr_baseline.pkl,")
    print("           sentiment_tfidf.pkl, resume_classifier.pkl")
    print("  plots/ : 18 PNG visualization files")
    print("\nStreamlit Apps:")
    print("  streamlit run track_1_sentiment_dashboard.py")
    print("  streamlit run track_2_resume_parser.py")
    print("  streamlit run track_3_content_moderation.py")


if __name__ == "__main__":
    main()
