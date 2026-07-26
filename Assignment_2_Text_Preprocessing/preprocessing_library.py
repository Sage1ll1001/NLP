import re
import emoji

# Contraction mapping dictionary for expansion
CONTRACTION_MAP = {
    "isn't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "cannot": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "it's": "it is",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "we'd": "we would",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "where's": "where is",
    "who'd": "who would",
    "who'll": "who will",
    "who're": "who are",
    "who's": "who is",
    "who've": "who have",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have"
}

def expand_contractions(text: str, contraction_mapping: dict = CONTRACTION_MAP) -> str:
    """
    Expand contractions in text (e.g. don't -> do not).
    """
    # Compile regex pattern of contraction keys
    pattern = re.compile(r'\b(' + '|'.join(re.escape(k) for k in contraction_mapping.keys()) + r')\b', re.IGNORECASE)
    
    def replace(match):
        word = match.group(0)
        # Handle case matching
        lower_word = word.lower()
        if lower_word in contraction_mapping:
            replacement = contraction_mapping[lower_word]
            if word[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement
        return word
        
    return pattern.sub(replace, text)

def remove_urls(text: str) -> str:
    """
    Remove URLs starting with http or https.
    """
    pattern = r'https?://[^\s]+|www\.[^\s]+'
    return re.sub(pattern, '', text)

def remove_mentions(text: str) -> str:
    """
    Remove Twitter-style username mentions (@username).
    """
    pattern = r'@[A-Za-z0-9_]+'
    return re.sub(pattern, '', text)

def handle_hashtags(text: str, keep_tag: bool = True) -> str:
    """
    Handle hashtags (#example).
    If keep_tag is True, keep the word but remove the '#' symbol.
    If keep_tag is False, remove the entire hashtag word.
    """
    if keep_tag:
        return re.sub(r'#([A-Za-z0-9_]+)', r'\1', text)
    else:
        return re.sub(r'#[A-Za-z0-9_]+', '', text)

def handle_emojis(text: str, mode: str = "remove") -> str:
    """
    Handle emojis in text.
    Modes:
    - 'remove': Remove emojis completely.
    - 'convert': Convert emojis to their text description (e.g. 👍 -> :thumbs_up:).
    """
    if mode == "convert":
        # Convert emoji to text representation
        return emoji.demojize(text, delimiters=(" ", " "))
    else:
        # Remove emojis completely
        return emoji.replace_emoji(text, replace="")

def handle_repeated_characters(text: str) -> str:
    """
    Normalize repeated characters (e.g. "sooooo happy" -> "so happy").
    Keep at most 2 repetitions.
    """
    # Replace character repetitions of 3 or more with 2 repetitions
    pattern = re.compile(r'(.)\1{2,}', re.IGNORECASE)
    return pattern.sub(r'\1\1', text)

def remove_numbers(text: str) -> str:
    """
    Remove digits/numbers from text.
    """
    return re.sub(r'\d+', '', text)

def remove_special_characters(text: str) -> str:
    """
    Remove punctuation and special characters, leaving only words/spaces.
    """
    # Keep alphanumeric characters and spaces
    return re.sub(r'[^a-zA-Z0-9\s]', '', text)

def clean_text(text: str, 
               keep_hashtags: bool = True, 
               emoji_mode: str = "remove", 
               remove_digits: bool = True) -> str:
    """
    Comprehensive clean pipeline that applies all clean sub-steps.
    """
    if not isinstance(text, str):
        return ""
        
    text = text.lower()
    text = expand_contractions(text)
    text = remove_urls(text)
    text = remove_mentions(text)
    text = handle_hashtags(text, keep_hashtags)
    text = handle_repeated_characters(text)
    text = handle_emojis(text, emoji_mode)
    if remove_digits:
        text = remove_numbers(text)
    text = remove_special_characters(text)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

if __name__ == "__main__":
    test_text = "I'm sooooo happy today! check this out: https://google.com @user #awesome 👍"
    print("Original:", test_text)
    print("Cleaned (remove emojis):", clean_text(test_text, emoji_mode="remove"))
    print("Cleaned (convert emojis):", clean_text(test_text, emoji_mode="convert"))
