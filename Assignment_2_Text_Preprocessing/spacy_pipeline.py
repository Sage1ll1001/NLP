import spacy
from spacy.pipeline import EntityRuler
from preprocessing_library import clean_text

def load_spacy_model(model_name: str = "en_core_web_sm"):
    """
    Load a spaCy model.
    """
    return spacy.load(model_name)

def basic_spacy_process(text: str, nlp) -> list:
    """
    Process text with spaCy model and extract token properties.
    """
    doc = nlp(text)
    token_details = []
    for token in doc:
        token_details.append({
            "text": token.text,
            "lemma": token.lemma_,
            "pos": token.pos_,
            "tag": token.tag_,
            "dep": token.dep_
        })
    return token_details

def extract_named_entities(doc) -> list:
    """
    Extract Named Entities (PERSON, ORG, GPE, etc.) and their labels.
    """
    return [(ent.text, ent.label_) for ent in doc.ents]

def add_custom_pipeline_components(nlp):
    """
    Extend the spaCy model with:
    1. Custom stop words
    2. Custom EntityRuler for specific patterns
    """
    # 1. Custom stopwords additions
    custom_stops = {"tweet", "post", "like"}
    for word in custom_stops:
        nlp.vocab[word].is_stop = True
        
    # 2. Add custom EntityRuler to check for HR / Tech keywords or custom entities
    # Check if entity_ruler already exists in pipeline
    if "entity_ruler" not in nlp.pipe_names:
        ruler = nlp.add_pipe("entity_ruler", before="ner")
        patterns = [
            {"label": "TECH_STACK", "pattern": [{"LOWER": "python"}]},
            {"label": "TECH_STACK", "pattern": [{"LOWER": "tensorflow"}]},
            {"label": "TECH_STACK", "pattern": [{"LOWER": "pytorch"}]},
            {"label": "TECH_STACK", "pattern": [{"LOWER": "nltk"}]},
            {"label": "TECH_STACK", "pattern": [{"LOWER": "spacy"}]}
        ]
        ruler.add_patterns(patterns)
    return nlp

def spacy_preprocess(text: str, nlp, custom_stopwords: list = None) -> list:
    """
    Complete spaCy Preprocessing Pipeline:
    1. Clean text using preprocessing_library
    2. Process using loaded spaCy model
    3. Filter stop words, punctuation, and optionally select tokens based on POS (e.g. nouns/adjs)
    4. Extract lemmas
    """
    cleaned = clean_text(text)
    doc = nlp(cleaned)
    
    sentiment_words = {"not", "no", "never", "nor", "neither", "but", "against"}
    
    preprocessed_tokens = []
    for token in doc:
        # Get word
        word = token.text
        # Keep if it is not stopword (unless it is sentiment-critical), not punctuation, and not whitespace
        is_custom_stop = False
        if custom_stopwords and word in custom_stopwords:
            is_custom_stop = True
            
        if (not token.is_stop or word in sentiment_words) and not token.is_punct and not token.is_space and not is_custom_stop:
            preprocessed_tokens.append(token.lemma_)
            
    return preprocessed_tokens

if __name__ == "__main__":
    nlp = load_spacy_model()
    nlp = add_custom_pipeline_components(nlp)
    test_text = "Apple is looking at buying U.K. startup for $1 billion. Python is an amazing tool!"
    doc = nlp(test_text)
    print("Entities:", extract_named_entities(doc))
    print("Preprocessed:", spacy_preprocess(test_text, nlp))
