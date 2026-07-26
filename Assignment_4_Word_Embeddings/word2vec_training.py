import os
import re
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from gensim.models import Word2Vec


def load_corpus_sentences():
    """
    Load a domain-specific corpus (20 newsgroups text) and preprocess into tokenized sentences.
    """
    print("Loading domain corpus (20 newsgroups)...")
    dataset = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    sentences = []
    
    for text in dataset.data[:3000]:  # subset for fast execution
        text = text.lower()
        # Sentence splitting
        raw_sents = re.split(r'[.!?]+', text)
        for sent in raw_sents:
            # Word tokenization keeping hyphens
            tokens = re.findall(r'\b[a-z0-9]+(?:-[a-z0-9]+)*\b', sent)
            if len(tokens) >= 3:
                sentences.append(tokens)

    print(f"Preprocessed {len(sentences):,} sentences for Word2Vec training.")
    return sentences


def train_custom_word2vec(sentences, vector_size=100, window=5, sg=1, epochs=10, min_count=5):
    """
    Train a Word2Vec model using Gensim.
    sg=1: Skip-gram, sg=0: CBOW
    """
    arch = "Skip-gram" if sg == 1 else "CBOW"
    print(f"Training Word2Vec ({arch}, size={vector_size}, window={window}, epochs={epochs})...")
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=4
    )
    return model


def experiment_hyperparameters(sentences):
    """
    Experiment with vector sizes, windows, and architectures.
    Returns DataFrame of hyperparameter experiment results.
    """
    configs = [
        {"sg": 1, "vector_size": 50,  "window": 5,  "name": "Skip-gram 50d"},
        {"sg": 1, "vector_size": 100, "window": 5,  "name": "Skip-gram 100d"},
        {"sg": 1, "vector_size": 200, "window": 5,  "name": "Skip-gram 200d"},
        {"sg": 0, "vector_size": 100, "window": 5,  "name": "CBOW 100d"},
        {"sg": 1, "vector_size": 100, "window": 2,  "name": "Skip-gram window=2"},
        {"sg": 1, "vector_size": 100, "window": 10, "name": "Skip-gram window=10"},
    ]
    
    results = []
    test_target = "space" if any("space" in s for s in sentences) else sentences[0][0]
    
    for cfg in configs:
        model = train_custom_word2vec(
            sentences,
            vector_size=cfg["vector_size"],
            window=cfg["window"],
            sg=cfg["sg"],
            epochs=5
        )
        vocab_size = len(model.wv)
        try:
            top_sim = model.wv.most_similar(test_target, topn=3)
            sim_str = ", ".join([f"{w}:{s:.2f}" for w, s in top_sim])
        except Exception:
            sim_str = "N/A"

        results.append({
            "Experiment": cfg["name"],
            "Architecture": "Skip-gram" if cfg["sg"] == 1 else "CBOW",
            "Vector Size": cfg["vector_size"],
            "Window": cfg["window"],
            "Vocab Size": vocab_size,
            "Top Similar to Target": sim_str
        })
        
    return pd.DataFrame(results)


def evaluate_similarities_and_analogies(model):
    """
    Evaluate similarity and analogy queries on trained Word2Vec model.
    """
    print("\n--- Word Similarity & Analogy Evaluation ---")
    words_to_test = ["space", "team", "game", "orbit", "player", "system"]
    sim_output = {}
    
    for word in words_to_test:
        if word in model.wv:
            sims = model.wv.most_similar(word, topn=5)
            sim_output[word] = sims
            print(f"Top similar to '{word}':", [w for w, s in sims])

    # Analogy Task: space + launch - orbit
    analogy_result = []
    try:
        analogy = model.wv.most_similar(positive=['space', 'launch'], negative=['orbit'], topn=3)
        print("Analogy (space + launch - orbit):", analogy)
        analogy_result = analogy
    except Exception as e:
        print("Analogy query skipped:", e)

    return sim_output, analogy_result


if __name__ == "__main__":
    sentences = load_corpus_sentences()
    model = train_custom_word2vec(sentences)
    model.save("word2vec_custom.model")
    print("Saved word2vec_custom.model")
    exp_df = experiment_hyperparameters(sentences)
    print(exp_df.to_string())
