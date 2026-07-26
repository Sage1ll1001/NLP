import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.corpus import wordnet
from preprocessing_library import clean_text

# Ensure required resources are downloaded
for resource, path in [
    ('punkt_tab', 'tokenizers/punkt_tab'),
    ('punkt', 'tokenizers/punkt'),
    ('stopwords', 'corpora/stopwords'),
    ('wordnet', 'corpora/wordnet'),
    ('averaged_perceptron_tagger_eng', 'taggers/averaged_perceptron_tagger_eng'),
    ('averaged_perceptron_tagger', 'taggers/averaged_perceptron_tagger'),
    ('omw-1.4', 'corpora/omw-1.4'),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

def get_wordnet_pos(treebank_tag):
    """
    Map POS tag to first character lemmatize() accepts.
    """
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def tokenize_text(text: str) -> dict:
    """
    Perform word and sentence tokenization.
    """
    word_tokens = word_tokenize(text)
    sent_tokens = sent_tokenize(text)
    split_tokens = text.split()
    return {
        "word_tokens": word_tokens,
        "sent_tokens": sent_tokens,
        "split_tokens": split_tokens
    }

def remove_stopwords(tokens: list, custom_words: list = None) -> list:
    """
    Remove stopwords from tokens using NLTK's English stopword list.
    Preserves sentiment-critical words like "not", "no", "never".
    """
    stop_words = set(stopwords.words('english'))
    # Preserve sentiment-critical words
    sentiment_words = {"not", "no", "never", "nor", "neither", "but", "against"}
    stop_words = stop_words - sentiment_words
    
    if custom_words:
        stop_words.update(custom_words)
        
    return [token for token in tokens if token not in stop_words]

def stem_and_lemmatize(tokens: list) -> dict:
    """
    Apply Porter Stemmer, Snowball Stemmer, and WordNet Lemmatizer (with POS tagging).
    """
    porter = PorterStemmer()
    snowball = SnowballStemmer('english')
    lemmatizer = WordNetLemmatizer()
    
    # Stemming
    porter_stems = [porter.stem(t) for t in tokens]
    snowball_stems = [snowball.stem(t) for t in tokens]
    
    # Lemmatization with POS tagging
    pos_tags = nltk.pos_tag(tokens)
    lemmatized = [lemmatizer.lemmatize(t, get_wordnet_pos(tag)) for t, tag in pos_tags]
    
    # Lemmatization without POS tagging (default is noun)
    lemmatized_raw = [lemmatizer.lemmatize(t) for t in tokens]
    
    return {
        "porter_stems": porter_stems,
        "snowball_stems": snowball_stems,
        "lemmatized_with_pos": lemmatized,
        "lemmatized_no_pos": lemmatized_raw
    }

def pos_tag_tokens(tokens: list) -> list:
    """
    Apply NLTK POS Tagging, return a list of (token, tag) tuples.
    """
    return nltk.pos_tag(tokens)

def nltk_preprocess(text: str, custom_stopwords: list = None) -> list:
    """
    Complete NLTK Preprocessing Pipeline:
    1. Clean text using preprocessing_library
    2. Word tokenization
    3. Stopword removal (preserving sentiment words)
    4. POS tagging
    5. WordNet Lemmatization using POS tags
    """
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    filtered = remove_stopwords(tokens, custom_stopwords)
    
    if not filtered:
        return []
        
    pos_tags = nltk.pos_tag(filtered)
    lemmatizer = WordNetLemmatizer()
    
    preprocessed = [lemmatizer.lemmatize(t, get_wordnet_pos(tag)) for t, tag in pos_tags]
    return preprocessed

if __name__ == "__main__":
    test_text = "The quick brown foxes are running and jumping over the lazy dog. They aren't slow!"
    print("Original:", test_text)
    print("NLTK Preprocessed:", nltk_preprocess(test_text))
