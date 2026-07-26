import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def get_bow_vectorizer(max_features=5000, min_df=2, max_df=0.9, binary=False):
    """Return a Bag-of-Words CountVectorizer."""
    return CountVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        binary=binary
    )


def get_tfidf_vectorizer(max_features=5000, norm='l2', use_idf=True,
                         smooth_idf=True, sublinear_tf=False):
    """Return a TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        norm=norm,
        use_idf=use_idf,
        smooth_idf=smooth_idf,
        sublinear_tf=sublinear_tf
    )


def get_ngram_vectorizer(ngram_range=(1, 2), max_features=10000):
    """Return a word-level N-gram TF-IDF vectorizer."""
    return TfidfVectorizer(ngram_range=ngram_range, max_features=max_features)


def get_char_ngram_vectorizer(ngram_range=(2, 4), max_features=10000):
    """Return a character-level N-gram vectorizer."""
    return TfidfVectorizer(analyzer='char_wb', ngram_range=ngram_range,
                           max_features=max_features)


def analyze_sparsity(X, vectorizer):
    """Print vocabulary size and sparsity of the matrix."""
    total = X.shape[0] * X.shape[1]
    non_zero = X.nnz
    sparsity = 100 * (1 - non_zero / total)
    print(f"  Vocab size : {X.shape[1]:,}")
    print(f"  Sparsity   : {sparsity:.2f}%")
    return sparsity


def get_top_features_by_weight(X, vectorizer, top_n=20) -> pd.DataFrame:
    """Return DataFrame of top N features by mean weight."""
    feature_names = vectorizer.get_feature_names_out()
    mean_weights = np.asarray(X.mean(axis=0)).flatten()
    top_idx = mean_weights.argsort()[::-1][:top_n]
    return pd.DataFrame({
        "Feature": [feature_names[i] for i in top_idx],
        "Mean Weight": [mean_weights[i] for i in top_idx]
    })


if __name__ == "__main__":
    corpus = ["The sport was amazing today.",
              "Science discovered a new planet in space.",
              "Baseball is the greatest sport in America.",
              "Astronomers detected a signal from deep space."]
    vec = TfidfVectorizer()
    X = vec.fit_transform(corpus)
    print("Vocab size:", len(vec.vocabulary_))
    print(get_top_features_by_weight(X, vec, top_n=5))
