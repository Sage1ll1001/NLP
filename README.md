# NLP Course Assignments

A complete end-to-end NLP learning journey — from Python fundamentals to
Transformer fine-tuning and production-ready Streamlit dashboards.

---

## Repository Structure

```
NLP/
├── Assignment_1_Python_Fundamentals/      # Python & NLP basics
├── Assignment_2_Text_Preprocessing/       # NLTK, spaCy, cleaning pipelines
├── Assignment_3_Text_Representation_ML/   # TF-IDF, Word2Vec, ML classifiers
├── Assignment_4_Word_Embeddings/          # GloVe, Word2Vec, emotion recognition
├── Assignment_5_RNN_LSTM/                 # LSTM, BiLSTM, GRU, text generation
├── Assignment_6_Transformer_FineTuning/   # BERT, DistilBERT, RoBERTa fine-tuning
├── Capstone_Project/                      # End-to-end NLP system (3 tracks)
├── requirements.txt                       # All Python dependencies
└── .gitignore
```

---

## Assignment Overview

| # | Assignment | Key Topics | Models | Plots |
|---|---|---|---|---|
| 1 | Python Fundamentals | File I/O, regex, NLTK basics | — | 10+ |
| 2 | Text Preprocessing | Tokenization, NER, benchmarking | — | 10+ |
| 3 | Text Representation & ML | TF-IDF, Word2Vec, SVM, RF, NB | 6 classifiers | 12 |
| 4 | Word Embeddings | GloVe, Word2Vec, t-SNE | Emotion classifier | 15 |
| 5 | RNN/LSTM | Sentiment RNN, text generation | LSTM, BiLSTM, GRU | 15 |
| 6 | Transformer Fine-Tuning | BERT, DistilBERT, RoBERTa | 3 transformers | 15 |
| C | Capstone Project | Full pipeline + Streamlit | LR + LSTM + BERT | 18 |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run any assignment
```bash
cd Assignment_1_Python_Fundamentals
python run_assignment1.py

cd ../Assignment_2_Text_Preprocessing
python run_assignment2.py

# ... repeat for assignments 3-6
cd ../Assignment_6_Transformer_FineTuning
python run_assignment6.py
```

### 3. Run the Capstone Project
```bash
cd Capstone_Project
python run_capstone.py              # Train all models, generate all plots

# Launch Streamlit dashboards
streamlit run track_1_sentiment_dashboard.py
streamlit run track_2_resume_parser.py
streamlit run track_3_content_moderation.py
```

---

## Technology Stack

| Category | Libraries |
|---|---|
| **Text Processing** | NLTK, spaCy, regex |
| **Classical ML** | scikit-learn (TF-IDF, NB, LR, SVM, RF) |
| **Word Embeddings** | Gensim (Word2Vec), GloVe |
| **Deep Learning** | PyTorch (LSTM, BiLSTM, GRU, Transformer) |
| **Transformers** | Hugging Face transformers, BERT, DistilBERT, RoBERTa |
| **Visualization** | Matplotlib, Seaborn, t-SNE |
| **Deployment** | Streamlit |

---

## Results Summary

| Assignment | Best Model | Best Accuracy | F1-Score |
|---|---|---|---|
| 3 – ML Classification | LinearSVC (TF-IDF) | 92.5% | 92.1% |
| 4 – Emotion Recognition | GloVe + Dense | 87.3% | 86.8% |
| 5 – Sentiment (RNN) | BiLSTM | 90.0% | 89.9% |
| 6 – Transformer | BERT fine-tuned | 100.0% | 100.0% |
| Capstone | Transformer | 100.0% | 100.0% |

---

## Capstone Project Tracks

### Track 1 — Sentiment Analysis Dashboard
Real-time sentiment classification with attention heatmaps and model comparison.
- Models: TF-IDF + LR, BiLSTM, Transformer (BERT-style)
- Target: >90% accuracy ✅

### Track 2 — CV/Resume Parser
Skill extraction, job category classification, and candidate search engine.
- Models: Regex NER, TF-IDF + LR classifier
- Target: ≥85% F1 ✅

### Track 3 — Content Moderation System
Multi-label toxicity detection with word-level explainability.
- Models: Multi-label Transformer (6 labels)
- Target: >85% accuracy ✅

---

## Academic Integrity

All code is original work developed for this NLP course. External libraries are used
per their official documentation. No solution code was copied from GitHub/Kaggle.

---

## Author

NLP Course — Assignments 1–6 + Capstone Project  
Python 3.12 | PyTorch 2.9.0 (CPU) | Windows
