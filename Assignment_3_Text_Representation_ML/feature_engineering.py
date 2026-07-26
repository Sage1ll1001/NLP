import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, issparse
from sklearn.feature_selection import SelectKBest, chi2, f_classif


# ─────────────────────────────────────────
# 1. Statistical / Structural Features
# ─────────────────────────────────────────
def extract_statistical_features(texts: list) -> pd.DataFrame:
    """
    Numeric features derived from the raw text character statistics:
    char count, word count, avg word length, sentence count,
    uppercase ratio, digit ratio, punctuation count.
    """
    rows = []
    for text in texts:
        words = text.split()
        sentences = re.split(r'[.!?]', text)
        sentences = [s for s in sentences if s.strip()]
        char_count = len(text)
        word_count = len(words)
        avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0
        sent_count = max(len(sentences), 1)
        upper_ratio = sum(1 for c in text if c.isupper()) / max(char_count, 1)
        digit_ratio = sum(1 for c in text if c.isdigit()) / max(char_count, 1)
        punct_count = sum(1 for c in text if c in ".,!?;:-")
        rows.append({
            "char_count": char_count,
            "word_count": word_count,
            "avg_word_length": round(avg_word_len, 3),
            "sentence_count": sent_count,
            "upper_ratio": round(upper_ratio, 4),
            "digit_ratio": round(digit_ratio, 4),
            "punctuation_count": punct_count,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# 2. Domain-specific Features
# ─────────────────────────────────────────
SPORT_KEYWORDS = {
    "baseball", "game", "team", "player", "run", "hit", "score",
    "inning", "pitch", "bat", "ball", "season", "league", "win", "loss"
}
SCIENCE_KEYWORDS = {
    "space", "nasa", "orbit", "planet", "rocket", "satellite", "shuttle",
    "astronaut", "star", "comet", "telescope", "universe", "galaxy", "launch"
}

def extract_domain_features(texts: list) -> pd.DataFrame:
    """
    Count occurrences of sport vs. science domain keywords.
    """
    rows = []
    for text in texts:
        tokens = set(re.findall(r'\b[a-z]+\b', text.lower()))
        rows.append({
            "sport_keyword_count": len(tokens & SPORT_KEYWORDS),
            "science_keyword_count": len(tokens & SCIENCE_KEYWORDS),
            "has_sport_keyword": int(bool(tokens & SPORT_KEYWORDS)),
            "has_science_keyword": int(bool(tokens & SCIENCE_KEYWORDS)),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# 3. Sentiment Lexicon Features (rule-based)
# ─────────────────────────────────────────
POSITIVE_WORDS = {"good", "great", "excellent", "best", "love", "amazing",
                  "wonderful", "fantastic", "superb", "win", "success"}
NEGATIVE_WORDS = {"bad", "worst", "terrible", "hate", "poor", "awful",
                  "horrible", "boring", "loss", "fail", "disappointing"}

def extract_sentiment_lexicon_features(texts: list) -> pd.DataFrame:
    rows = []
    for text in texts:
        tokens = set(re.findall(r'\b[a-z]+\b', text.lower()))
        pos = len(tokens & POSITIVE_WORDS)
        neg = len(tokens & NEGATIVE_WORDS)
        rows.append({
            "positive_word_count": pos,
            "negative_word_count": neg,
            "sentiment_score": pos - neg,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# 4. Combine TF-IDF + Custom Features
# ─────────────────────────────────────────
def combine_features(tfidf_matrix, custom_df: pd.DataFrame):
    """
    Horizontally stack a sparse TF-IDF matrix with a dense custom feature DataFrame.
    """
    from scipy.sparse import csr_matrix
    custom_sparse = csr_matrix(custom_df.values.astype(float))
    return hstack([tfidf_matrix, custom_sparse])


# ─────────────────────────────────────────
# 5. Feature Selection
# ─────────────────────────────────────────
def select_features(X, y, method='chi2', k=2000):
    """
    Apply SelectKBest feature selection.
    Returns (X_selected, fitted_selector).
    """
    scorer = chi2 if method == 'chi2' else f_classif
    # chi2 requires non-negative values; make sparse matrix non-negative
    if method == 'chi2':
        from scipy.sparse import issparse
        import scipy.sparse as sp
        if issparse(X):
            X = X.copy()
            X.data = np.abs(X.data)
    selector = SelectKBest(scorer, k=min(k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    print(f"  Feature selection: {X.shape[1]} -> {X_selected.shape[1]} features")
    return X_selected, selector


if __name__ == "__main__":
    sample = ["Baseball game was great today!", "NASA launched a rocket into space."]
    print(extract_statistical_features(sample))
    print(extract_domain_features(sample))
    print(extract_sentiment_lexicon_features(sample))
