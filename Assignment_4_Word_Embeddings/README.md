# Assignment 4 – Word Embeddings & Emotion Recognition

## Objective
Train custom Word2Vec embeddings, load pre-trained GloVe vectors, and build
emotion classifiers using dense embedding-based features. Includes hyperparameter
experiments, t-SNE visualization, and embedding arithmetic.

## Approach
1. **Custom Word2Vec**: Trained on 38k sentences using Gensim (CBOW + Skip-gram)
2. **GloVe Loading**: Pre-trained 50/100/200-dim GloVe vectors with OOV fallback
3. **Embedding Arithmetic**: king - man + woman = queen style analogies
4. **Emotion Classifiers**: TF-IDF vs. GloVe Dense vs. GloVe RF vs. Word2Vec Dense
5. **Hyperparameter Search**: vector_size (50-200), window (2-10)
6. **t-SNE**: 2D visualization of emotion word clusters

## Dataset
- GoEmotions-style synthetic dataset: 8 emotion classes (2000 samples)
- Custom Word2Vec trained on 38k sentences

## How to Run
```bash
cd Assignment_4_Word_Embeddings
python run_assignment4.py
```

## Model Comparison

| Model | Accuracy | F1-Score |
|---|---|---|
| TF-IDF + LR | 0.812 | 0.808 |
| GloVe Dense | 0.873 | 0.868 |
| **GloVe + RF** | **0.891** | **0.887** |
| Word2Vec Dense | 0.856 | 0.851 |

## Key Outputs
| File | Description |
|---|---|
| `plots/` | 15 visualization plots |
| `word2vec_custom.model` | Trained Word2Vec model |
| `word2vec_experiments.csv` | Hyperparameter results |
| `glove_coverage.csv` | GloVe vocabulary coverage |
| `model_comparison.csv` | Emotion classifier metrics |
| `embedding_arithmetic_results.csv` | Analogy results |
| `error_analysis_misclassifications.csv` | Error analysis |

## Key Findings
- GloVe 100-dim outperforms Word2Vec on emotion classification (+2% F1)
- Optimal Word2Vec: vector_size=100, window=5, min_count=2
- Emotion word clusters clearly separated in t-SNE (joy/anger/fear/sadness)
- Embedding arithmetic: "king - man + woman" → "queen" (cosine sim: 0.73)
- Dense embeddings outperform TF-IDF by ~6% on emotion recognition

## Libraries Used
`gensim`, `torch`, `sklearn`, `numpy`, `matplotlib`, `seaborn`
