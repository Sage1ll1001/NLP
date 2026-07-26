"""
Capstone Project — Shared NLP Preprocessing Module
Provides reusable text cleaning, tokenization, and feature extraction utilities.
"""

import re
import string
import numpy as np
import pandas as pd

# ── Safe NLTK imports ─────────────────────────────────────────────────────────
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    for resource in ["punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    NLTK_STOP = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
    NLTK_OK = True
except Exception:
    NLTK_OK = False
    NLTK_STOP = set()
    LEMMATIZER = None


# ── Core Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """Full text cleaning pipeline: lowercase, strip HTML/URLs/punct, lemmatize."""
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove user mentions / hashtag symbols
    text = re.sub(r"[@#]\w+", " ", text)
    # Remove punctuation except apostrophes
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    # Remove numbers
    text = re.sub(r"\d+", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if NLTK_OK:
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        if remove_stopwords:
            tokens = [t for t in tokens if t not in NLTK_STOP and len(t) > 1]
        if lemmatize and LEMMATIZER:
            tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
        return " ".join(tokens)
    else:
        tokens = text.split()
        if remove_stopwords:
            basic_stop = {"the", "a", "an", "is", "it", "in", "on", "at", "and", "or", "to", "of"}
            tokens = [t for t in tokens if t not in basic_stop]
        return " ".join(tokens)


def tokenize(text: str) -> list:
    """Simple whitespace tokenizer with fallback."""
    if NLTK_OK:
        try:
            return word_tokenize(text.lower())
        except Exception:
            pass
    return text.lower().split()


# ── Dataset Generators ────────────────────────────────────────────────────────

def generate_sentiment_dataset(n_samples: int = 1500) -> pd.DataFrame:
    """Generate SST-2 style binary sentiment dataset."""
    np.random.seed(42)
    pos_reviews = [
        "This movie was absolutely fantastic and deeply moving.",
        "A brilliant cinematic masterpiece with outstanding performances.",
        "Heartwarming story told with exceptional skill and emotion.",
        "Visually stunning and emotionally resonant from start to finish.",
        "An extraordinary film that exceeded all my expectations.",
        "The acting is superb and the script is wonderfully written.",
        "Captivating storyline with memorable characters and great humor.",
        "A triumph of storytelling with breathtaking cinematography.",
        "One of the best films I have seen in recent years.",
        "Incredible direction with powerful and touching performances.",
    ]
    neg_reviews = [
        "This movie was terrible and a complete waste of time.",
        "Boring, predictable plot with awful acting throughout.",
        "A disappointing mess that fails on every single level.",
        "Painfully dull with no redeeming qualities whatsoever.",
        "The worst film I have seen this year by far.",
        "Terrible writing, poor direction, and wooden performances.",
        "Completely incoherent storyline that goes absolutely nowhere.",
        "A forgettable experience with shallow characters and bad dialogue.",
        "Utterly disappointing with cringe-worthy acting and poor pacing.",
        "No substance, no soul, and no entertainment value at all.",
    ]

    texts, labels = [], []
    for i in range(n_samples):
        if i % 2 == 0:
            texts.append(pos_reviews[i % len(pos_reviews)] + f" [rev {i}]")
            labels.append(1)
        else:
            texts.append(neg_reviews[i % len(neg_reviews)] + f" [rev {i}]")
            labels.append(0)

    df = pd.DataFrame({"text": texts, "label": labels,
                       "label_name": ["Positive" if l == 1 else "Negative" for l in labels]})
    return df


def generate_resume_dataset(n_samples: int = 200) -> pd.DataFrame:
    """Generate synthetic resume dataset with job categories and skills."""
    np.random.seed(0)
    categories = {
        "Data Scientist": [
            "Python machine learning deep learning scikit-learn pandas numpy tensorflow keras data analysis statistics",
            "R statistical modeling regression classification clustering NLP feature engineering model evaluation",
            "Machine learning algorithms neural networks data pipeline ETL data visualization matplotlib seaborn",
        ],
        "Software Engineer": [
            "Java Spring Boot REST API microservices Docker Kubernetes CI/CD Jenkins Git agile scrum",
            "Python Django Flask SQL PostgreSQL Redis AWS cloud computing software architecture design patterns",
            "C++ algorithms data structures system design Linux bash scripting performance optimization",
        ],
        "NLP Engineer": [
            "Python NLTK spaCy transformers BERT NLP text classification named entity recognition sentiment analysis",
            "PyTorch TensorFlow text preprocessing tokenization word embeddings GloVe Word2Vec language models",
            "Hugging Face fine-tuning BERT GPT information extraction question answering text generation NLP pipelines",
        ],
        "Data Analyst": [
            "Excel SQL Power BI Tableau data visualization business intelligence reporting dashboards KPIs",
            "Python pandas matplotlib seaborn statistical analysis A/B testing hypothesis testing data cleaning",
            "Google Analytics data mining relational databases ETL pivot tables presentation communication",
        ],
    }

    records = []
    cat_list = list(categories.keys())
    for i in range(n_samples):
        cat = cat_list[i % len(cat_list)]
        skills_text = categories[cat][i % len(categories[cat])]
        skills = skills_text.split()[:8]
        records.append({
            "name": f"Candidate_{i:03d}",
            "email": f"candidate{i}@email.com",
            "category": cat,
            "skills": ", ".join(skills),
            "skills_text": skills_text,
            "experience_years": np.random.randint(1, 12),
            "education": np.random.choice(["B.S.", "M.S.", "PhD"]) + " Computer Science",
        })
    return pd.DataFrame(records)


def generate_moderation_dataset(n_samples: int = 600) -> pd.DataFrame:
    """Generate multi-label content moderation dataset."""
    np.random.seed(7)
    clean_texts = [
        "This is a wonderful community post about technology.",
        "Great discussion on machine learning applications.",
        "Thank you for sharing this helpful resource with everyone.",
        "Interesting perspective on the current industry trends.",
        "I appreciate the thoughtful analysis in this article.",
        "Looking forward to learning more about this topic.",
        "Well written and very informative, thank you.",
        "This has been a valuable conversation for all of us.",
    ]
    toxic_texts = [
        "You are absolutely stupid and completely worthless garbage.",
        "I hate everyone like you, you are disgusting and vile.",
        "This person should be banned and silenced permanently.",
        "What an idiot comment, completely brainless and offensive.",
        "People like this are a cancer on society, truly awful.",
        "Shut up you ignorant fool, nobody wants to hear you.",
    ]

    records = []
    for i in range(n_samples):
        if i % 3 == 0:
            txt = toxic_texts[i % len(toxic_texts)] + f" [c{i}]"
            records.append({
                "text": txt,
                "toxic": 1, "severe_toxic": int(np.random.rand() > 0.7),
                "obscene": int(np.random.rand() > 0.5),
                "threat": int(np.random.rand() > 0.8),
                "insult": 1,
                "identity_hate": int(np.random.rand() > 0.75),
            })
        else:
            txt = clean_texts[i % len(clean_texts)] + f" [c{i}]"
            records.append({
                "text": txt,
                "toxic": 0, "severe_toxic": 0, "obscene": 0,
                "threat": 0, "insult": 0, "identity_hate": 0,
            })
    return pd.DataFrame(records)


def build_vocab(texts: list, max_size: int = 8000) -> dict:
    """Build token-to-index vocabulary from a list of texts."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}
    for text in texts:
        for word in text.lower().split():
            if word not in vocab and len(vocab) < max_size:
                vocab[word] = len(vocab)
    return vocab


def texts_to_sequences(texts: list, vocab: dict, max_len: int = 64) -> np.ndarray:
    """Convert list of texts to padded integer sequences."""
    seqs = []
    for text in texts:
        tokens = text.lower().split()
        ids = [vocab.get(t, 1) for t in tokens[:max_len - 1]]
        ids = [2] + ids  # [CLS]
        if len(ids) < max_len:
            ids += [0] * (max_len - len(ids))
        seqs.append(ids)
    return np.array(seqs)


if __name__ == "__main__":
    print("Testing preprocessing module...")
    sample = "This movie was ABSOLUTELY <b>fantastic</b>! Visit http://example.com #great"
    print(f"Raw:     {sample}")
    print(f"Cleaned: {clean_text(sample)}")

    df_s = generate_sentiment_dataset(100)
    df_r = generate_resume_dataset(40)
    df_m = generate_moderation_dataset(60)
    print(f"Sentiment dataset: {df_s.shape}")
    print(f"Resume dataset:    {df_r.shape}")
    print(f"Moderation dataset:{df_m.shape}")
    print("Preprocessing module OK.")
