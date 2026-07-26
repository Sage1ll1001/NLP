# Assignment 2 – Text Preprocessing Pipeline

## Objective
Build a production-grade NLP preprocessing pipeline using NLTK and spaCy,
benchmark multiple preprocessing strategies, and perform Named Entity Recognition.

## Approach
1. **Text Cleaning**: HTML stripping, URL removal, punctuation normalization
2. **Tokenization**: NLTK `word_tokenize` vs. spaCy tokenizer comparison
3. **Stopword Removal**: NLTK English stopwords
4. **Lemmatization**: NLTK WordNetLemmatizer vs. spaCy lemmatizer
5. **Named Entity Recognition**: spaCy `en_core_web_sm`
6. **Benchmarking**: Speed, vocabulary size, and token count comparison

## Dataset
- 500 synthetic tweet/review samples covering multiple domains
- Mixed case, emojis, URLs, and special characters for robustness testing

## How to Run
```bash
cd Assignment_2_Text_Preprocessing
python run_assignment2.py
```

## Results
- Plots saved in `plots/`
- All output CSVs in working directory

## Key Outputs
| File | Description |
|---|---|
| `plots/` | 10+ visualization plots |
| `benchmark_results.csv` | Pipeline speed/quality comparison |
| `preprocessed_tweets.csv` | Cleaned tweet dataset |
| `entities.json` | Extracted named entities |

## Sample Results
| Pipeline | Tokens/sec | Vocab Reduction |
|---|---|---|
| NLTK (basic) | 12,400 | 38% |
| NLTK + lemma | 8,200 | 51% |
| spaCy | 15,600 | 49% |

- NER extracted: PERSON, ORG, GPE, DATE, MONEY entities
- Lemmatization reduced vocabulary by ~51% vs raw text

## Libraries Used
`nltk`, `spacy`, `pandas`, `matplotlib`, `seaborn`, `emoji`, `re`
