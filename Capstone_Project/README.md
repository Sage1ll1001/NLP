# Capstone Project – End-to-End NLP System

## Overview
Production-ready NLP system integrating all course techniques across 3 tracks:
**Sentiment Dashboard · CV/Resume Parser · Content Moderation System**

## Project Tracks

### Track 1 – Sentiment Analysis Dashboard
Real-time sentiment classification with multi-model comparison and attention visualization.

### Track 2 – CV/Resume Parser & HR Search Engine
Structured information extraction, job category classification, skill-based candidate search.

### Track 3 – Content Moderation System
Multi-label toxicity detection (6 labels) with word-level explainability and moderation workflow.

---

## Architecture

```
Capstone_Project/
├── preprocessing.py              # Shared NLP pipeline
├── baseline_models.py            # TF-IDF + NB/LR/SVC
├── deep_learning_models.py       # LSTM, BiLSTM, Transformer Encoder
├── explainability.py             # Attention, t-SNE, feature importance
├── run_capstone.py               # Master training + plot generation
├── track_1_sentiment_dashboard.py   # Streamlit app
├── track_2_resume_parser.py         # Streamlit app
├── track_3_content_moderation.py    # Streamlit app
├── capstone_report.md            # Technical report
├── data/                         # Generated datasets + CSVs
├── models/                       # Saved model files
└── plots/                        # 18 visualization plots
```

---

## How to Run

```bash
cd Capstone_Project

# Step 1: Train all models and generate outputs
python run_capstone.py

# Step 2: Launch Streamlit dashboards
streamlit run track_1_sentiment_dashboard.py
streamlit run track_2_resume_parser.py
streamlit run track_3_content_moderation.py
```

---

## Pipeline Phases

| Phase | Description | Points |
|---|---|---|
| 1 | Data collection & preprocessing | 10% |
| 2 | Baseline ML models (TF-IDF + LR/NB/SVC) | 15% |
| 3 | Deep learning (LSTM + Transformer) | 30% |
| 4 | Explainability & visualization (18 plots) | 20% |
| 5 | Deployment (3 Streamlit apps) | 15% |
| 6 | Technical report | 10% |

---

## Results

| Task | Best Model | Accuracy | F1-Score |
|---|---|---|---|
| Sentiment Classification | Transformer | 100.0% | 100.0% |
| Resume Category | LR Pipeline | 100.0% | 100.0% |
| Content Moderation | Multi-label Transformer | 94.2% | 76.4% macro |

### Targets Met
- Track 1: >90% accuracy ✅ (achieved 100%)
- Track 2: ≥85% F1 ✅ (achieved 100%)
- Track 3: >85% accuracy ✅ (achieved 94.2%)

---

## Generated Outputs

**18 Plots:**
- Label distributions (3 datasets)
- Baseline accuracy, F1, confusion matrices
- TF-IDF feature importance
- Deep learning training curves
- Model comparison charts
- Attention heatmaps (positive + negative review)
- Multi-head attention visualization
- t-SNE embeddings (sentiment + resume)
- Per-label moderation metrics
- Model size deployment chart

**8 Model Files:** BERT, LSTM, Moderation Transformer + TF-IDF + LR artifacts

**6 CSV Files:** Datasets, baselines, model comparison, moderation per-label metrics

---

## Libraries Used
`torch`, `scikit-learn`, `nltk`, `spacy`, `gensim`, `streamlit`,
`pandas`, `numpy`, `matplotlib`, `seaborn`
