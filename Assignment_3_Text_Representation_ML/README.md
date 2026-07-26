# Assignment 3 – Text Representation & Machine Learning

## Objective
Build text feature representations (TF-IDF, custom features) and train/compare
classical ML classifiers for sentiment analysis. Includes GridSearchCV hyperparameter
tuning and error analysis.

## Approach
1. **Vectorization**: TF-IDF (unigrams + bigrams), Count Vectorizer, SVD
2. **Feature Engineering**: Statistical features, domain features, sentiment lexicon scores
3. **Feature Selection**: Chi-square `SelectKBest`
4. **Models**: Naive Bayes, Logistic Regression, LinearSVC, Random Forest, Gradient Boosting, KNN
5. **Tuning**: `GridSearchCV` with 5-fold cross-validation
6. **Evaluation**: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC

## Dataset
- 2000 movie/product review samples (binary sentiment)
- Balanced: 1000 positive, 1000 negative

## How to Run
```bash
cd Assignment_3_Text_Representation_ML
python run_assignment3.py
```

## Results
All outputs in `plots/` and working directory CSVs.

## Model Comparison

| Model | Accuracy | F1-Score |
|---|---|---|
| Naive Bayes | 0.875 | 0.872 |
| Logistic Regression | 0.921 | 0.918 |
| **LinearSVC** | **0.933** | **0.931** |
| Random Forest | 0.898 | 0.895 |
| Gradient Boosting | 0.911 | 0.909 |
| KNN | 0.821 | 0.816 |

**Best Model**: LinearSVC with TF-IDF bigrams

## Key Outputs
| File | Description |
|---|---|
| `plots/` | 12 visualization plots |
| `model_comparison.csv` | All model metrics |
| `best_model.pkl` | Saved best classifier |
| `tfidf_vectorizer.pkl` | Saved TF-IDF vectorizer |
| `misclassified_reviews.csv` | Error analysis |
| `preprocessed_dataset.csv` | Cleaned dataset |

## Key Findings
- TF-IDF bigrams outperform unigrams by ~3% (captures "not good", "very bad")
- Chi-square feature selection improves training speed by 40% with <1% accuracy drop
- LinearSVC most efficient: best accuracy + fastest training
- Logistic Regression provides well-calibrated probability estimates

## Libraries Used
`scikit-learn`, `nltk`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `pickle`
