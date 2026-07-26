import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import norm

def load_text(filepath: str, encoding: str = "utf-8") -> str:
    """
    Load text from a file. Handles utf-8 and fallback encodings.
    """
    try:
        with open(filepath, "r", encoding=encoding) as f:
            return f.read()
    except UnicodeDecodeError:
        print(f"Unicode decode error with {encoding}, trying latin-1 fallback...")
        with open(filepath, "r", encoding="latin-1") as f:
            return f.read()
    except Exception as e:
        print(f"Error loading file {filepath}: {e}")
        return ""

def display_basic_stats(text: str) -> dict:
    """
    Calculate and print basic text statistics:
    - Total characters, words, sentences.
    - Average word length.
    - Average sentence length (in words).
    """
    total_chars = len(text)
    
    # Tokenize words using basic regex
    words = re.findall(r'\b\w+\b', text)
    total_words = len(words)
    
    # Split sentences using punctuation
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    total_sentences = len(sentences)
    
    avg_word_len = sum(len(w) for w in words) / total_words if total_words > 0 else 0
    avg_sentence_len = total_words / total_sentences if total_sentences > 0 else 0
    
    stats = {
        "total_characters": total_chars,
        "total_words": total_words,
        "total_sentences": total_sentences,
        "avg_word_length": round(avg_word_len, 2),
        "avg_sentence_length": round(avg_sentence_len, 2)
    }
    
    print("\n--- Basic Statistics ---")
    for k, v in stats.items():
        print(f"{k.replace('_', ' ').title()}: {v}")
    return stats

def extract_emails(text: str) -> list:
    """
    Extract all email addresses using regular expressions.
    """
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    emails = re.findall(pattern, text)
    unique_emails = list(set(emails))
    print(f"Found {len(emails)} emails ({len(unique_emails)} unique).")
    return unique_emails

def extract_phones(text: str) -> list:
    """
    Extract and normalize phone numbers in formats:
    - (123) 456-7890
    - 123-456-7890
    - +1-123-456-7890
    
    Normalizes them to +1-XXX-XXX-XXXX format.
    """
    # Pattern matches standard phone number formats
    pattern = r'(?:\+1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})'
    matches = re.findall(pattern, text)
    
    normalized_phones = []
    for match in matches:
        normalized = f"+1-{match[0]}-{match[1]}-{match[2]}"
        normalized_phones.append(normalized)
        
    unique_phones = list(set(normalized_phones))
    print(f"Found {len(matches)} phone numbers ({len(unique_phones)} unique).")
    return unique_phones

def extract_urls(text: str) -> dict:
    """
    Extract all URLs and categorize them by domain name.
    """
    # Simple URL extraction regex
    pattern = r'https?://(?:www\.)?([a-zA-Z0-9.-]+)(?:/[^\s]*)?'
    matches = re.findall(pattern, text)
    
    domain_counts = Counter(matches)
    print(f"Found {len(matches)} URLs across {len(domain_counts)} unique domains.")
    return dict(domain_counts)

def extract_custom_patterns(text: str) -> dict:
    """
    Extract dates (DD/MM/YYYY, MM-DD-YYYY, Month DD, YYYY) and 
    currency amounts ($100, £50, €75).
    """
    # Date patterns
    date_patterns = [
        r'\b\d{2}/\d{2}/\d{4}\b',   # DD/MM/YYYY
        r'\b\d{2}-\d{2}-\d{4}\b',   # MM-DD-YYYY
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b' # Month DD, YYYY
    ]
    
    dates = []
    for p in date_patterns:
        dates.extend(re.findall(p, text))
        
    # Currency pattern
    currency_pattern = r'[\$\£\€]\d+(?:\.\d{2})?'
    currencies = re.findall(currency_pattern, text)
    
    print(f"Found {len(dates)} dates and {len(currencies)} currency mentions.")
    return {
        "dates": list(set(dates)),
        "currencies": list(set(currencies))
    }

def calculate_word_frequency(text: str) -> dict:
    """
    Tokenize text and calculate word frequencies. Lowercased, punctuation removed.
    """
    # Convert to lowercase and find all word tokens
    words = re.findall(r'\b\w+\b', text.lower())
    # Exclude numeric digits from word frequency representation
    words = [w for w in words if not w.isdigit()]
    return dict(Counter(words))

def analyze_stats_numpy(word_freq: dict) -> dict:
    """
    Perform statistical analysis on word frequencies using NumPy.
    Calculates mean, median, standard deviation, and percentiles (25th, 50th, 75th).
    """
    freqs = np.array(list(word_freq.values()))
    
    if len(freqs) == 0:
        return {}
        
    stats = {
        "mean_frequency": float(np.mean(freqs)),
        "median_frequency": float(np.median(freqs)),
        "std_dev_frequency": float(np.std(freqs)),
        "percentile_25": float(np.percentile(freqs, 25)),
        "percentile_50": float(np.percentile(freqs, 50)),
        "percentile_75": float(np.percentile(freqs, 75))
    }
    
    print("\n--- NumPy Word Frequency Stats ---")
    for k, v in stats.items():
        print(f"{k.replace('_', ' ').title()}: {v:.2f}")
    return stats

def analyze_character_distribution(text: str) -> dict:
    """
    Analyze character frequency distribution, find vowel-to-consonant ratio,
    and identify most/least common characters.
    """
    # Filter to alphabet characters only
    chars = [c.lower() for c in text if c.isalpha()]
    total_alpha = len(chars)
    
    if total_alpha == 0:
        return {}
        
    char_counts = Counter(chars)
    
    vowels = set('aeiou')
    vowel_count = sum(char_counts[v] for v in vowels)
    consonant_count = total_alpha - vowel_count
    
    ratio = vowel_count / consonant_count if consonant_count > 0 else float('inf')
    
    most_common = char_counts.most_common(5)
    least_common = char_counts.most_common()[:-6:-1]
    
    stats = {
        "vowel_consonant_ratio": round(ratio, 3),
        "most_common_characters": most_common,
        "least_common_characters": least_common
    }
    
    print("\n--- Character Analysis ---")
    print(f"Vowel to Consonant Ratio: {ratio:.3f}")
    print(f"Most Common Characters: {most_common}")
    print(f"Least Common Characters: {least_common}")
    return stats

def analyze_sentences(text: str) -> dict:
    """
    Extract all sentences using regex, calculate sentence length distribution,
    and find the longest and shortest sentences.
    """
    # Split sentences using punctuation
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return {}
        
    # Word count per sentence
    sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
    
    longest_idx = np.argmax(sentence_lengths)
    shortest_idx = np.argmin(sentence_lengths)
    
    stats = {
        "longest_sentence": sentences[longest_idx],
        "longest_length": int(sentence_lengths[longest_idx]),
        "shortest_sentence": sentences[shortest_idx],
        "shortest_length": int(sentence_lengths[shortest_idx])
    }
    
    print("\n--- Sentence Analysis ---")
    print(f"Longest Sentence ({stats['longest_length']} words): '{stats['longest_sentence'][:80]}...'")
    print(f"Shortest Sentence ({stats['shortest_length']} words): '{stats['shortest_sentence']}'")
    return stats

def generate_dashboard(word_freq: dict, text: str, save_path: str = "dashboard.png"):
    """
    Create a 2x2 subplot dashboard combining key visualizations and save it.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Top 20 Word Frequency Bar Chart (Horizontal)
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:20]
    words, freqs = zip(*sorted_words)
    
    axes[0, 0].barh(words[::-1], freqs[::-1], color='skyblue')
    axes[0, 0].set_title("Top 20 Most Frequent Words", fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel("Frequency")
    for index, value in enumerate(freqs[::-1]):
        axes[0, 0].text(value, index, f" {value}", va='center', fontsize=9)
        
    # 2. Word Length Distribution Histogram
    word_lengths = [len(w) for w in word_freq.keys()]
    axes[0, 1].hist(word_lengths, bins=range(1, 20), color='salmon', edgecolor='black', alpha=0.7, density=True)
    axes[0, 1].set_title("Word Length Distribution", fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel("Word Length")
    axes[0, 1].set_ylabel("Density")
    
    # Fit normal distribution curve
    if len(word_lengths) > 1:
        mu, std = norm.fit(word_lengths)
        xmin, xmax = axes[0, 1].get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        axes[0, 1].plot(x, p, 'r-', linewidth=2, label=f'Fit (μ={mu:.2f}, σ={std:.2f})')
        axes[0, 1].legend()
        
    # 3. Top 15 Characters Bar Chart (excluding spaces)
    chars = [c.lower() for c in text if c.isalpha()]
    char_counts = Counter(chars).most_common(15)
    char_labels, char_freqs = zip(*char_counts)
    axes[1, 0].bar(char_labels, char_freqs, color='lightgreen', edgecolor='black')
    axes[1, 0].set_title("Top 15 Character Frequencies", fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel("Count")
    
    # 4. Sentence Length Box Plot
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
    
    axes[1, 1].boxplot(sentence_lengths, orientation='horizontal', patch_artist=True,
                       boxprops=dict(facecolor="plum", color="purple"),
                       medianprops=dict(color="purple", linewidth=2))
    axes[1, 1].set_title("Sentence Length Statistics (Word Count)", fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel("Number of Words")
    axes[1, 1].set_yticks([])
    
    plt.suptitle("Text Statistics & Visualization Dashboard", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nDashboard saved to: {save_path}")
    plt.close()

def generate_individual_plots(word_freq: dict, text: str):
    """
    Generate and save individual plots for the submission:
    1. word_frequency.png
    2. word_length_distribution.png
    3. character_frequency.png
    4. sentence_length_box_plot.png
    5. punctuation_frequency.png
    6. zipf_law.png
    """
    # 1. Word frequency
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:20]
    words, freqs = zip(*sorted_words)
    plt.figure(figsize=(10, 6))
    plt.barh(words[::-1], freqs[::-1], color='skyblue')
    plt.title("Top 20 Most Frequent Words")
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig("word_frequency.png", dpi=150)
    plt.close()

    # 2. Word length distribution
    word_lengths = [len(w) for w in word_freq.keys()]
    plt.figure(figsize=(10, 6))
    plt.hist(word_lengths, bins=range(1, 20), color='salmon', edgecolor='black', alpha=0.7, density=True)
    if len(word_lengths) > 1:
        mu, std = norm.fit(word_lengths)
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 100)
        p = norm.pdf(x, mu, std)
        plt.plot(x, p, 'r-', linewidth=2, label=f'Fit (μ={mu:.2f}, σ={std:.2f})')
        plt.legend()
    plt.title("Word Length Distribution")
    plt.xlabel("Word Length")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig("word_length_distribution.png", dpi=150)
    plt.close()

    # 3. Character frequency
    chars = [c.lower() for c in text if c.isalpha()]
    char_counts = Counter(chars).most_common(15)
    char_labels, char_freqs = zip(*char_counts)
    plt.figure(figsize=(10, 6))
    plt.bar(char_labels, char_freqs, color='lightgreen', edgecolor='black')
    plt.title("Top 15 Character Frequencies")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("character_frequency.png", dpi=150)
    plt.close()

    # 4. Sentence length box plot
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
    plt.figure(figsize=(10, 4))
    plt.boxplot(sentence_lengths, orientation='horizontal', patch_artist=True,
                boxprops=dict(facecolor="plum", color="purple"),
                medianprops=dict(color="purple", linewidth=2))
    plt.title("Sentence Length Statistics")
    plt.xlabel("Number of Words")
    plt.yticks([])
    plt.tight_layout()
    plt.savefig("sentence_length_box_plot.png", dpi=150)
    plt.close()

    # 5. Punctuation frequency
    punctuation = [c for c in text if c in '.,!?;:"\'()-']
    punc_counts = Counter(punctuation).most_common(10)
    if punc_counts:
        punc_labels, punc_freqs = zip(*punc_counts)
        plt.figure(figsize=(10, 6))
        plt.bar(punc_labels, punc_freqs, color='goldenrod', edgecolor='black')
        plt.title("Top Punctuation Frequencies")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig("punctuation_frequency.png", dpi=150)
        plt.close()

    # 6. Zipf's Law Plot
    sorted_freqs = sorted(word_freq.values(), reverse=True)
    ranks = np.arange(1, len(sorted_freqs) + 1)
    plt.figure(figsize=(10, 6))
    plt.loglog(ranks, sorted_freqs, marker=".", label="Actual frequencies", color='purple')
    log_ranks = np.log(ranks)
    log_freqs = np.log(sorted_freqs)
    slope, intercept = np.polyfit(log_ranks, log_freqs, 1)
    fitted_freqs = np.exp(intercept) * (ranks ** slope)
    plt.loglog(ranks, fitted_freqs, 'r--', label=f"Zipf's Law Fit (slope={slope:.2f})")
    plt.title("Zipf's Law Analysis (Log-Log Plot)")
    plt.xlabel("Rank")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.savefig("zipf_law.png", dpi=150)
    plt.close()
    print("Individual plots (including Zipf's Law) saved successfully!")

def analyze_with_pandas(word_freq: dict) -> pd.DataFrame:
    """
    Construct Pandas DataFrame and run groupby / pivot operations.
    """
    words = list(word_freq.keys())
    freqs = list(word_freq.values())
    
    vowels = set('aeiou')
    
    data = {
        "frequency": freqs,
        "length": [len(w) for w in words],
        "first_char": [w[0] for w in words],
        "vowel_count": [sum(1 for char in w if char in vowels) for w in words]
    }
    
    df = pd.DataFrame(data, index=words)
    
    # Groupby operations
    print("\n--- Groupby: Word Length Stats ---")
    length_group = df.groupby("length")["frequency"].agg(["count", "mean", "sum"]).head(10)
    print(length_group)
    
    print("\n--- Groupby: First Character (Top 10) ---")
    char_group = df.groupby("first_char")["frequency"].agg(["count", "sum"]).sort_values(by="sum", ascending=False).head(10)
    print(char_group)
    
    # Pivot Table: Word Length vs First Char Frequency Sum
    print("\n--- Pivot Table Example (Truncated) ---")
    pivot_df = df.pivot_table(
        values="frequency",
        index="first_char",
        columns="length",
        aggfunc="sum",
        fill_value=0
    ).head(10)
    print(pivot_df)
    
    return df

if __name__ == "__main__":
    filepath = "data/alice.txt"
    raw_text = load_text(filepath)
    
    if not raw_text:
        print("Empty text or file not found. Exiting.")
        exit(1)
        
    # Inject dummy regex matches into the text for testing pattern extraction
    test_appendix = """
    === DUMMY TEST PATTERNS FOR REGEX EXTRACTION ===
    Emails: support@gutenberg.org, info@example.com, john.doe-123@sub.domain.co
    Phones: (123) 456-7890, +1-987-654-3210, 456-789-0123
    URLs: https://gutenberg.org/ebooks/11, http://www.example.com/test/index.html, https://github.com/lewis-carroll
    Dates: 15/08/2026, 12-31-2025, July 04, 1776, October 26, 2026
    Currencies: $150.50, £20, €99
    """
    full_text_for_regex = raw_text + "\n" + test_appendix
    
    # 1. Run stats
    stats = display_basic_stats(raw_text)
    
    # Save statistics CSV
    stats_df = pd.DataFrame(list(stats.items()), columns=["Metric", "Value"])
    stats_df.to_csv("document_statistics.csv", index=False)
    
    # 2. Run regex extractions on text containing test appendix
    emails = extract_emails(full_text_for_regex)
    phones = extract_phones(full_text_for_regex)
    urls = extract_urls(full_text_for_regex)
    custom = extract_custom_patterns(full_text_for_regex)
    
    # Save patterns JSON
    patterns_output = {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "dates": custom["dates"],
        "currencies": custom["currencies"]
    }
    with open("extracted_patterns.json", "w") as f:
        json.dump(patterns_output, f, indent=4)
        
    # 3. Clean text (remove URLs, emails, normalize spacing)
    # Simple cleaning script for outputting cleaned_text.txt
    cleaned = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '', raw_text)
    cleaned = re.sub(r'https?://[^\s]+', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    with open("cleaned_text.txt", "w", encoding="utf-8") as f:
        f.write(cleaned[:50000]) # Keep it readable size
        
    # 4. Word frequency
    word_freq = calculate_word_frequency(raw_text)
    
    # 5. NumPy & Character stats
    numpy_stats = analyze_stats_numpy(word_freq)
    char_stats = analyze_character_distribution(raw_text)
    sentence_stats = analyze_sentences(raw_text)
    
    # 6. Pandas Data Analysis
    pandas_df = analyze_with_pandas(word_freq)
    
    # 7. Generate visualizations
    generate_individual_plots(word_freq, raw_text)
    generate_dashboard(word_freq, raw_text, save_path="dashboard.png")
    
    print("\nAssignment 1 Pipeline successfully completed!")
