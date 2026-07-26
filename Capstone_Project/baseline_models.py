"""
Capstone Project — Baseline ML Models
TF-IDF + Naive Bayes, Logistic Regression, LinearSVC for sentiment & moderation.
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from preprocessing import (
    generate_sentiment_dataset, generate_resume_dataset,
    generate_moderation_dataset, clean_text
)


# ── Sentiment Baseline ────────────────────────────────────────────────────────

def train_sentiment_baselines(df: pd.DataFrame):
    """Train NB, LR, SVC baselines on binary sentiment dataset."""
    print("  Training sentiment baseline models...")

    texts = [clean_text(t) for t in df["text"].tolist()]
    labels = df["label"].tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_tr_tf = tfidf.fit_transform(X_tr)
    X_te_tf  = tfidf.transform(X_te)

    # Make non-negative for MultinomialNB
    from scipy.sparse import csr_matrix
    X_tr_nn = csr_matrix(X_tr_tf.copy())
    X_tr_nn.data = np.abs(X_tr_nn.data)
    X_te_nn = csr_matrix(X_te_tf.copy())
    X_te_nn.data = np.abs(X_te_nn.data)

    models = {
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=500, random_state=42),
        "LinearSVC": LinearSVC(C=1.0, max_iter=2000, random_state=42),
    }

    records = []
    trained = {}
    for name, clf in models.items():
        if name == "Naive Bayes":
            clf.fit(X_tr_nn, y_tr)
            preds = clf.predict(X_te_nn)
        else:
            clf.fit(X_tr_tf, y_tr)
            preds = clf.predict(X_te_tf)

        acc  = accuracy_score(y_te, preds)
        prec = precision_score(y_te, preds, zero_division=0)
        rec  = recall_score(y_te, preds, zero_division=0)
        f1   = f1_score(y_te, preds, zero_division=0)
        cm   = confusion_matrix(y_te, preds)

        records.append({
            "Model": name, "Task": "Sentiment",
            "Accuracy": round(acc, 4), "Precision": round(prec, 4),
            "Recall": round(rec, 4), "F1-Score": round(f1, 4)
        })
        trained[name] = (clf, tfidf, preds, y_te, cm)
        print(f"    {name}: Acc={acc:.4f}  F1={f1:.4f}")

    return pd.DataFrame(records), trained, tfidf, X_te, y_te


# ── Resume Category Classifier Baseline ──────────────────────────────────────

def train_resume_classifier(df: pd.DataFrame):
    """Train LR classifier on resume job categories."""
    print("  Training resume category classifier...")

    texts  = [clean_text(t) for t in df["skills_text"].tolist()]
    labels = df["category"].tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=42))
    ])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)

    acc = accuracy_score(y_te, preds)
    f1  = f1_score(y_te, preds, average="macro", zero_division=0)
    cm  = confusion_matrix(y_te, preds, labels=sorted(set(labels)))

    print(f"    Resume classifier: Acc={acc:.4f}  Macro-F1={f1:.4f}")

    records = [{"Model": "LR Resume Classifier", "Task": "Resume Category",
                "Accuracy": round(acc, 4), "Precision": round(f1, 4),
                "Recall": round(f1, 4), "F1-Score": round(f1, 4)}]

    return pd.DataFrame(records), pipe, preds, y_te, cm, sorted(set(labels))


# ── Content Moderation Multi-Label Baseline ───────────────────────────────────

def train_moderation_baselines(df: pd.DataFrame):
    """Train multi-label classifiers for 6 toxicity labels."""
    print("  Training content moderation baseline models...")

    label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    texts  = [clean_text(t) for t in df["text"].tolist()]
    Y      = df[label_cols].values

    X_tr, X_te, Y_tr, Y_te = train_test_split(
        texts, Y, test_size=0.25, random_state=42
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_tr_tf = tfidf.fit_transform(X_tr)
    X_te_tf  = tfidf.transform(X_te)

    # Per-label binary classifiers
    all_preds = np.zeros_like(Y_te)
    for i, col in enumerate(label_cols):
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=42, class_weight="balanced")
        clf.fit(X_tr_tf, Y_tr[:, i])
        all_preds[:, i] = clf.predict(X_te_tf)

    macro_f1 = f1_score(Y_te, all_preds, average="macro", zero_division=0)
    per_label_f1 = f1_score(Y_te, all_preds, average=None, zero_division=0)

    print(f"    Moderation (per-label LR): Macro-F1={macro_f1:.4f}")

    records = [{"Model": f"LR_{col}", "Task": "Moderation",
                "Accuracy": round(accuracy_score(Y_te[:, i], all_preds[:, i]), 4),
                "Precision": 0, "Recall": 0,
                "F1-Score": round(per_label_f1[i], 4)}
               for i, col in enumerate(label_cols)]

    return pd.DataFrame(records), tfidf, all_preds, Y_te


# ── Save Baseline Artifacts ───────────────────────────────────────────────────

def save_baseline(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Saved: {path}")


def predict_sentiment(text: str, tfidf, model) -> tuple:
    """Predict sentiment for a single text. Returns (label, confidence)."""
    vec = tfidf.transform([clean_text(text)])
    label = int(model.predict(vec)[0])
    try:
        proba = model.predict_proba(vec)[0]
        conf = float(proba[label])
    except AttributeError:
        conf = 1.0
    return label, conf


def predict_category(text: str, pipe) -> tuple:
    """Predict resume job category. Returns (category, confidence)."""
    vec = pipe.named_steps["tfidf"].transform([clean_text(text)])
    label = pipe.named_steps["clf"].predict(vec)[0]
    try:
        proba = pipe.named_steps["clf"].predict_proba(vec)[0]
        cats  = pipe.named_steps["clf"].classes_
        conf  = float(proba[list(cats).index(label)])
    except Exception:
        conf = 1.0
    return label, conf


if __name__ == "__main__":
    from preprocessing import generate_sentiment_dataset, generate_resume_dataset, generate_moderation_dataset
    print("Training baseline models...")
    df_s = generate_sentiment_dataset()
    df_r = generate_resume_dataset()
    df_m = generate_moderation_dataset()

    s_df, s_trained, s_tfidf, _, _ = train_sentiment_baselines(df_s)
    r_df, r_pipe, _, _, _, _ = train_resume_classifier(df_r)
    m_df, m_tfidf, _, _ = train_moderation_baselines(df_m)

    print("\nSentiment Baselines:")
    print(s_df.to_string(index=False))
    print("\nResume Classifier:")
    print(r_df.to_string(index=False))
    print("\nAll baselines trained OK.")
