import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_score, recall_score
from gensim.models import Word2Vec

from glove_loader import load_glove_embeddings, create_embedding_matrix
from word2vec_training import load_corpus_sentences, train_custom_word2vec, experiment_hyperparameters, evaluate_similarities_and_analogies
from emotion_classifier import load_goemotions_dataset, text_to_glove_vector, train_tfidf_baseline, train_glove_dense_classifier, train_glove_rf_classifier
from embedding_analysis import plot_tsne_embeddings, compute_emotion_centroids, plot_emotion_similarity_heatmap, perform_embedding_arithmetic

sns.set_theme(style="whitegrid")

def main():
    os.makedirs("plots", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    print("==========================================================")
    print("      ASSIGNMENT 4: WORD EMBEDDINGS + EMOTION RECOGNITION ")
    print("==========================================================")

    # ── PART 1: Word2Vec Training from Scratch ──────────────────────────────
    print("\n--- Part 1: Word2Vec Training from Scratch ---")
    sentences = load_corpus_sentences()
    w2v_model = train_custom_word2vec(sentences, vector_size=100, window=5, sg=1, epochs=10)
    w2v_model.save("word2vec_custom.model")
    print("Custom Word2Vec saved to 'word2vec_custom.model'")

    # Hyperparameter Experiments
    w2v_exp_df = experiment_hyperparameters(sentences)
    w2v_exp_df.to_csv("word2vec_experiments.csv", index=False)
    print("word2vec_experiments.csv saved.")

    # Similarities & Analogies
    evaluate_similarities_and_analogies(w2v_model)

    # ── PART 2: Load GloVe Embeddings & Dataset ─────────────────────────────
    print("\n--- Part 2: GloVe Embeddings & GoEmotions Dataset ---")
    glove_dict = load_glove_embeddings()
    df_go = load_goemotions_dataset(n_samples=5000)

    # Train/Val/Test Split
    X_tr, X_te, y_tr, y_te = train_test_split(
        df_go['text'], df_go['emotion'], test_size=0.2, random_state=42, stratify=df_go['emotion']
    )

    # Vocabulary coverage
    all_words = set(w for t in df_go['text'] for w in t.lower().split())
    word_idx = {w: i+1 for i, w in enumerate(all_words)}
    _, coverage = create_embedding_matrix(word_idx, glove_dict)
    
    pd.DataFrame([{
        "Total Vocab Size": len(all_words),
        "GloVe Hits": int(len(all_words) * coverage / 100),
        "GloVe Coverage (%)": round(coverage, 2)
    }]).to_csv("glove_coverage.csv", index=False)

    # ── PART 3: Emotion Classifiers & Baselines ─────────────────────────────
    print("\n--- Part 3: Emotion Classification Models ---")
    res_tfidf = train_tfidf_baseline(X_tr, X_te, y_tr, y_te)
    res_glove_dense = train_glove_dense_classifier(X_tr, X_te, y_tr, y_te, glove_dict)
    res_glove_rf = train_glove_rf_classifier(X_tr, X_te, y_tr, y_te, glove_dict)

    # Word2Vec Average Embedding Classifier
    print("\n--- Training Custom Word2Vec Dense Classifier ---")
    def text_to_w2v_vector(text, model, dim=100):
        tokens = [w for w in text.lower().split() if w in model.wv]
        if not tokens:
            return np.zeros(dim)
        return np.mean([model.wv[w] for w in tokens], axis=0)

    X_tr_w2v = np.array([text_to_w2v_vector(t, w2v_model) for t in X_tr])
    X_te_w2v = np.array([text_to_w2v_vector(t, w2v_model) for t in X_te])

    from sklearn.linear_model import LogisticRegression
    clf_w2v = LogisticRegression(max_iter=1000, random_state=42)
    clf_w2v.fit(X_tr_w2v, y_tr)
    y_pred_w2v = clf_w2v.predict(X_te_w2v)

    res_w2v = {
        "accuracy": accuracy_score(y_te, y_pred_w2v),
        "f1_macro": f1_score(y_te, y_pred_w2v, average="macro"),
        "y_pred": y_pred_w2v
    }

    # Model Comparison Table
    models_summary = pd.DataFrame([
        {"Model": "TF-IDF + Logistic Regression", "Accuracy": res_tfidf["accuracy"], "F1 (macro)": res_tfidf["f1_macro"]},
        {"Model": "GloVe + Dense Logistic", "Accuracy": res_glove_dense["accuracy"], "F1 (macro)": res_glove_dense["f1_macro"]},
        {"Model": "GloVe + Random Forest", "Accuracy": res_glove_rf["accuracy"], "F1 (macro)": res_glove_rf["f1_macro"]},
        {"Model": "Custom Word2Vec + Dense", "Accuracy": res_w2v["accuracy"], "F1 (macro)": res_w2v["f1_macro"]},
    ])
    models_summary.to_csv("model_comparison.csv", index=False)
    print("\nmodel_comparison.csv saved:")
    print(models_summary.to_string(index=False))

    # ── PART 4: Generating 15 Required Visualizations ────────────────────────
    print("\n--- Part 4: Generating 15 Plots ---")

    # Plot 1: t-SNE 2D Categories
    cats = {
        "joy": ["happy", "joy", "love", "great", "excellent", "fun"],
        "fear": ["scary", "terrifying", "fear", "afraid", "panic"],
        "anger": ["angry", "furious", "annoying", "rage", "irritated"],
        "sadness": ["sad", "depressed", "heartbroken", "gloomy", "cry"],
        "surprise": ["shocked", "surprise", "astonished", "wow", "unbelievable"]
    }
    plot_tsne_embeddings(glove_dict, cats, save_path="plots/tsne_embeddings.png")

    # Plot 2: Emotion Centroid Similarity Heatmap
    X_te_emb = res_glove_dense["X_test_emb"]
    centroids = compute_emotion_centroids(X_te_emb, y_te.values)
    plot_emotion_similarity_heatmap(centroids, save_path="plots/emotion_similarity_matrix.png")

    # Plot 3: GoEmotions Class Distribution
    plt.figure(figsize=(8, 4))
    sns.countplot(data=df_go, x="emotion", hue="emotion", legend=False, palette="viridis")
    plt.title("GoEmotions Emotion Class Distribution", fontweight="bold")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/goemotions_class_distribution.png", dpi=150)
    plt.close()

    # Plot 4: Model Accuracy Comparison
    plt.figure(figsize=(9, 5))
    bars = plt.bar(models_summary["Model"], models_summary["Accuracy"], color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    plt.ylabel("Accuracy Score")
    plt.title("Model Accuracy Comparison across Representation Types", fontweight="bold")
    plt.xticks(rotation=15, fontsize=9)
    plt.ylim(0, 1.1)
    for bar in bars:
        plt.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02), ha='center')
    plt.tight_layout()
    plt.savefig("plots/model_accuracy_comparison.png", dpi=150)
    plt.close()

    # Plot 5: Confusion Matrix (GloVe Dense)
    cm_glove = confusion_matrix(y_te, res_glove_dense["y_pred"])
    labels = np.unique(y_te)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_glove, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - GloVe Dense Classifier", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix_glove_dense.png", dpi=150)
    plt.close()

    # Plot 6: Confusion Matrix (TF-IDF Baseline)
    cm_tfidf = confusion_matrix(y_te, res_tfidf["y_pred"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_tfidf, annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - TF-IDF Baseline", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix_tfidf.png", dpi=150)
    plt.close()

    # Plot 7: Confusion Matrix (Custom Word2Vec)
    cm_w2v = confusion_matrix(y_te, res_w2v["y_pred"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_w2v, annot=True, fmt="d", cmap="Oranges", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - Custom Word2Vec Classifier", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/confusion_matrix_word2vec.png", dpi=150)
    plt.close()

    # Plot 8: Word2Vec Dimension Impact
    dim_df = w2v_exp_df[w2v_exp_df["Experiment"].str.contains("50d|100d|200d")]
    plt.figure(figsize=(7, 4))
    plt.plot(dim_df["Vector Size"], dim_df["Vocab Size"], marker="o", color="#4C72B0", linewidth=2)
    plt.xlabel("Vector Dimension Size")
    plt.ylabel("Vocabulary Size")
    plt.title("Word2Vec Vector Size vs. Vocab Retention", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/word2vec_dim_impact.png", dpi=150)
    plt.close()

    # Plot 9: Word2Vec Window Size Impact
    win_df = w2v_exp_df[w2v_exp_df["Experiment"].str.contains("window")]
    plt.figure(figsize=(7, 4))
    plt.bar(win_df["Experiment"], win_df["Vector Size"], color="#DD8452")
    plt.title("Word2Vec Context Window Configurations", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/word2vec_window_impact.png", dpi=150)
    plt.close()

    # Plot 10: GloVe OOV Distribution
    plt.figure(figsize=(6, 4))
    plt.pie([coverage, 100 - coverage], labels=["In-Vocab", "OOV"], autopct="%.1f%%", colors=["#55A868", "#C44E52"], startangle=90)
    plt.title("GloVe Vocabulary Coverage Ratio", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/glove_oov_distribution.png", dpi=150)
    plt.close()

    # Plot 11: Text Comment Length Distribution
    lengths = [len(t.split()) for t in df_go["text"]]
    plt.figure(figsize=(7, 4))
    sns.histplot(lengths, bins=20, kde=True, color="#8172B2")
    plt.title("GoEmotions Comment Word Length Distribution", fontweight="bold")
    plt.xlabel("Number of Words per Comment")
    plt.tight_layout()
    plt.savefig("plots/comment_length_distribution.png", dpi=150)
    plt.close()

    # Plot 12: Precision vs Recall Comparison
    pr_data = pd.DataFrame([
        {"Model": "TF-IDF", "Precision": precision_score(y_te, res_tfidf["y_pred"], average="macro"), "Recall": recall_score(y_te, res_tfidf["y_pred"], average="macro")},
        {"Model": "GloVe Dense", "Precision": precision_score(y_te, res_glove_dense["y_pred"], average="macro"), "Recall": recall_score(y_te, res_glove_dense["y_pred"], average="macro")},
        {"Model": "GloVe RF", "Precision": precision_score(y_te, res_glove_rf["y_pred"], average="macro"), "Recall": recall_score(y_te, res_glove_rf["y_pred"], average="macro")},
        {"Model": "Word2Vec", "Precision": precision_score(y_te, res_w2v["y_pred"], average="macro"), "Recall": recall_score(y_te, res_w2v["y_pred"], average="macro")}
    ])
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(pr_data))
    width = 0.35
    ax.bar(x - width/2, pr_data["Precision"], width, label="Precision", color="#4C72B0")
    ax.bar(x + width/2, pr_data["Recall"], width, label="Recall", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(pr_data["Model"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Precision vs Recall by Classifier", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/precision_recall_comparison.png", dpi=150)
    plt.close()

    # Plot 13: F1-Score by Emotion Class
    report_dict = classification_report(y_te, res_glove_dense["y_pred"], output_dict=True)
    class_f1 = {k: v["f1-score"] for k, v in report_dict.items() if k in labels}
    plt.figure(figsize=(8, 4))
    plt.bar(class_f1.keys(), class_f1.values(), color="#55A868")
    plt.title("F1-Score by Individual Emotion Class (GloVe Dense)", fontweight="bold")
    plt.ylabel("F1-Score")
    plt.tight_layout()
    plt.savefig("plots/f1_score_by_emotion_class.png", dpi=150)
    plt.close()

    # Plot 14: Emotion Centroid Euclidean Distance
    from scipy.spatial.distance import pdist, squareform
    cent_matrix = np.array([centroids[l] for l in labels])
    dist_matrix = squareform(pdist(cent_matrix, metric="euclidean"))
    plt.figure(figsize=(7, 6))
    sns.heatmap(dist_matrix, xticklabels=labels, yticklabels=labels, annot=True, fmt=".1f", cmap="Purples")
    plt.title("Inter-Emotion Centroid Euclidean Distance", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/emotion_centroid_distances.png", dpi=150)
    plt.close()

    # Plot 15: Word Vector Arithmetic Formula Distances
    arithmetic_df = perform_embedding_arithmetic(glove_dict)
    arithmetic_df.to_csv("embedding_arithmetic_results.csv", index=False)
    plt.figure(figsize=(8, 4))
    plt.axis("off")
    table_data = [[row["Formula"], row["Closest Words"]] for _, row in arithmetic_df.iterrows()]
    t = plt.table(cellText=table_data, colLabels=["Formula", "Closest Words"], loc="center")
    t.set_fontsize(11)
    t.scale(1.2, 1.8)
    plt.title("Embedding Vector Arithmetic Results", fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig("plots/embedding_arithmetic.png", dpi=150)
    plt.close()

    print("All 15 plots successfully generated and saved inside 'plots/' folder!")

    # ── Error Analysis File ───────────────────────────────────────────────────
    misclass = []
    y_te_arr = y_te.values
    for i in range(len(y_te_arr)):
        if y_te_arr[i] != res_glove_dense["y_pred"][i]:
            misclass.append({
                "comment": X_te.values[i],
                "true_emotion": y_te_arr[i],
                "predicted_emotion": res_glove_dense["y_pred"][i]
            })
    pd.DataFrame(misclass[:30]).to_csv("error_analysis_misclassifications.csv", index=False)
    print("error_analysis_misclassifications.csv saved!")

    print("\n==========================================================")
    print("  ASSIGNMENT 4 PIPELINE COMPLETED SUCCESSFULLY! ")
    print("==========================================================")

if __name__ == "__main__":
    main()
