# Assignment 1 – Python Fundamentals & NLP Basics

## Objective
Build foundational Python skills for NLP: file I/O, regex, string processing,
NLTK tokenization, POS tagging, and basic text statistics.

## Approach
1. Text file reading/writing and regex-based extraction
2. NLTK word tokenization and POS tagging
3. Frequency distributions and word statistics
4. Basic text visualization (word clouds, frequency charts)

## Dataset
- Synthetic literary text samples (poems, reviews, news snippets)
- Generated programmatically for reproducibility

## How to Run
```bash
cd Assignment_1_Python_Fundamentals
python run_assignment1.py
```

## Results
- Plots saved in `plots/`
- CSVs saved in working directory

## Key Outputs
| File | Description |
|---|---|
| `plots/` | 10+ visualization plots |
| `word_freq.csv` | Word frequency tables |
| `pos_tags.csv` | POS tag distributions |

## Sample Results
- Most frequent words identified across text corpora
- POS distribution: Nouns ~35%, Verbs ~18%, Adjectives ~12%
- Regex successfully extracted emails, dates, and phone numbers

## Libraries Used
`nltk`, `re`, `collections`, `matplotlib`, `pandas`
