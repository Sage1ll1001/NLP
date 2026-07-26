import time
import os
import sys
import psutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from nltk_pipeline import nltk_preprocess, tokenize_text, stem_and_lemmatize
from spacy_pipeline import spacy_preprocess, load_spacy_model, add_custom_pipeline_components, extract_named_entities

def get_process_memory():
    """
    Get current process RAM memory usage in MB.
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_benchmarks():
    print("Loading dataset...")
    df = pd.read_csv("data/tweets.csv")
    
    # Identify text column
    text_col = None
    for col in ["text", "text_text", "tweet", "SentimentText"]:
        if col in df.columns:
            text_col = col
            break
    if text_col is None:
        # Fallback to first column that contains strings
        for col in df.columns:
            if df[col].dtype == object:
                text_col = col
                break
                
    if text_col is None:
        raise ValueError("Could not find a text column in the dataset.")
        
    print(f"Using text column: '{text_col}'")
    texts = df[text_col].dropna().astype(str).tolist()
    
    # Initialize spaCy
    nlp = load_spacy_model()
    nlp = add_custom_pipeline_components(nlp)
    
    # Ensure subsets are available
    sizes = [1000, 5000, 10000]
    nltk_times = []
    spacy_times = []
    
    nltk_mems = []
    spacy_mems = []
    
    print("\n--- Running Speed and Memory Benchmarks ---")
    for size in sizes:
        subset = texts[:size]
        print(f"Processing subset of size: {size}...")
        
        # NLTK Benchmark
        mem_before = get_process_memory()
        start = time.time()
        nltk_results = [nltk_preprocess(t) for t in subset]
        nltk_duration = time.time() - start
        mem_after = get_process_memory()
        
        nltk_times.append(nltk_duration)
        nltk_mems.append(mem_after - mem_before)
        
        # spaCy Benchmark
        mem_before = get_process_memory()
        start = time.time()
        spacy_results = [spacy_preprocess(t, nlp) for t in subset]
        spacy_duration = time.time() - start
        mem_after = get_process_memory()
        
        spacy_times.append(spacy_duration)
        spacy_mems.append(mem_after - mem_before)
        
        print(f"NLTK: {nltk_duration:.2f}s | spaCy: {spacy_duration:.2f}s")
        
    # Generate Output CSV Table
    results_df = pd.DataFrame({
        "Subset Size": sizes,
        "NLTK Time (s)": nltk_times,
        "spaCy Time (s)": spacy_times,
        "NLTK Speed (tweets/s)": [s / t for s, t in zip(sizes, nltk_times)],
        "spaCy Speed (tweets/s)": [s / t for s, t in zip(sizes, spacy_times)],
        "NLTK RAM Delta (MB)": nltk_mems,
        "spaCy RAM Delta (MB)": spacy_mems
    })
    results_df.to_csv("benchmark_results.csv", index=False)
    print("\nBenchmark results saved to: benchmark_results.csv")
    
    # ------------------ Visualizations ------------------
    print("\nGenerating visualizations...")
    os.makedirs("plots", exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Plot 1: Speed Comparison Line Plot
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, nltk_times, marker='o', label='NLTK Pipeline', color='blue', linewidth=2)
    plt.plot(sizes, spacy_times, marker='s', label='spaCy Pipeline', color='orange', linewidth=2)
    plt.title("Processing Time vs. Dataset Size")
    plt.xlabel("Number of Tweets")
    plt.ylabel("Execution Time (seconds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/processing_time_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Speed (tweets/sec) Bar Chart
    plt.figure(figsize=(8, 5))
    bar_width = 0.35
    index = np.arange(len(sizes))
    plt.bar(index - bar_width/2, [s/t for s, t in zip(sizes, nltk_times)], bar_width, label='NLTK', color='blue', alpha=0.7)
    plt.bar(index + bar_width/2, [s/t for s, t in zip(sizes, spacy_times)], bar_width, label='spaCy', color='orange', alpha=0.7)
    plt.title("Throughput Comparison (tweets/second)")
    plt.xlabel("Subset Size")
    plt.ylabel("Tweets Processed per Second")
    plt.xticks(index, [str(s) for s in sizes])
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/throughput_comparison.png", dpi=150)
    plt.close()

    # Plot 3: RAM Consumption Delta Comparison
    plt.figure(figsize=(8, 5))
    plt.bar(index - bar_width/2, nltk_mems, bar_width, label='NLTK RAM Delta', color='lightblue', edgecolor='black')
    plt.bar(index + bar_width/2, spacy_mems, bar_width, label='spaCy RAM Delta', color='wheat', edgecolor='black')
    plt.title("RAM Consumption Overhead during Processing")
    plt.xlabel("Subset Size")
    plt.ylabel("RAM Usage Increase (MB)")
    plt.xticks(index, [str(s) for s in sizes])
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/ram_consumption_comparison.png", dpi=150)
    plt.close()

    # Processing details on subset of 1000 for NLP metrics
    sample_texts = texts[:1000]
    
    # Plot 4 & 5: Tweet Length Distribution Before/After Preprocessing
    lengths_before = [len(t) for t in sample_texts]
    cleaned_texts = [spacy_preprocess(t, nlp) for t in sample_texts]
    lengths_after = [len(" ".join(t)) for t in cleaned_texts]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(lengths_before, ax=axes[0], kde=True, color='purple', bins=30)
    axes[0].set_title("Tweet Length Distribution Before Preprocessing")
    axes[0].set_xlabel("Length (Characters)")
    
    sns.histplot(lengths_after, ax=axes[1], kde=True, color='teal', bins=30)
    axes[1].set_title("Tweet Length Distribution After Preprocessing")
    axes[1].set_xlabel("Length (Characters)")
    plt.tight_layout()
    plt.savefig("plots/length_distribution_comparison.png", dpi=150)
    plt.close()

    # Plot 6: POS Tag Distribution (spaCy POS)
    pos_tags = []
    for t in sample_texts[:500]:
        doc = nlp(t)
        pos_tags.extend([token.pos_ for token in doc])
    pos_counts = Counter(pos_tags).most_common(8)
    labels, counts = zip(*pos_counts)
    
    plt.figure(figsize=(8, 8))
    plt.pie(counts, labels=labels, autopct='%1.1f%%', colors=sns.color_palette("pastel"))
    plt.title("POS Tag Distribution (First 500 Tweets)")
    plt.tight_layout()
    plt.savefig("plots/pos_tag_distribution.png", dpi=150)
    plt.close()

    # Plot 7: Named Entity Frequency Horizontal Bar Chart
    entities = []
    for t in sample_texts[:500]:
        doc = nlp(t)
        entities.extend([ent[1] for ent in extract_named_entities(doc)])
    ent_counts = Counter(entities).most_common(10)
    if ent_counts:
        ent_labels, ent_freqs = zip(*ent_counts)
        plt.figure(figsize=(10, 5))
        plt.barh(ent_labels[::-1], ent_freqs[::-1], color='lightcoral', edgecolor='black')
        plt.title("Top Named Entity Frequencies")
        plt.xlabel("Count")
        plt.tight_layout()
        plt.savefig("plots/ner_frequencies.png", dpi=150)
        plt.close()

    # Plot 8: Stopword Removal Impact (Token count before vs after stopwords)
    stopword_impact = []
    for t in sample_texts[:200]:
        words = t.split()
        no_stops = [w for w in words if not nlp.vocab[w.lower()].is_stop]
        stopword_impact.append((len(words), len(no_stops)))
    w_before, w_after = zip(*stopword_impact)
    
    plt.figure(figsize=(8, 5))
    plt.hist([w_before, w_after], label=['With Stopwords', 'Stopwords Removed'], color=['grey', 'green'], alpha=0.7, bins=15)
    plt.title("Stopword Removal Impact on Word Count")
    plt.xlabel("Words per Tweet")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/stopword_removal_impact.png", dpi=150)
    plt.close()

    # Plot 9: Token Count Distributions (NLTK vs spaCy tokens)
    nltk_lengths = [len(nltk_preprocess(t)) for t in sample_texts]
    spacy_lengths = [len(spacy_preprocess(t, nlp)) for t in sample_texts]
    
    plt.figure(figsize=(8, 5))
    sns.kdeplot(nltk_lengths, label='NLTK Tokens count', fill=True, color='blue', alpha=0.4)
    sns.kdeplot(spacy_lengths, label='spaCy Tokens count', fill=True, color='orange', alpha=0.4)
    plt.title("Tokens Count Distribution per Tweet")
    plt.xlabel("Token Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/token_count_distributions.png", dpi=150)
    plt.close()

    # Plot 10: Vocabulary Venn Diagram (NLTK vs spaCy unique tokens overlap)
    print("Generating Venn diagram of vocabulary overlap...")
    nltk_vocab = set(token for tokens in nltk_results for token in tokens)
    spacy_vocab = set(token for tokens in spacy_results for token in tokens)
    only_nltk = len(nltk_vocab - spacy_vocab)
    only_spacy = len(spacy_vocab - nltk_vocab)
    both = len(nltk_vocab & spacy_vocab)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    from matplotlib.patches import Circle
    c1 = Circle((0.38, 0.5), 0.35, color='royalblue', alpha=0.5, label='NLTK')
    c2 = Circle((0.62, 0.5), 0.35, color='tomato', alpha=0.5, label='spaCy')
    ax.add_patch(c1)
    ax.add_patch(c2)
    ax.text(0.22, 0.5, f"NLTK only\n{only_nltk}", ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    ax.text(0.78, 0.5, f"spaCy only\n{only_spacy}", ha='center', va='center', fontsize=12, fontweight='bold', color='white')
    ax.text(0.5, 0.5, f"Both\n{both}", ha='center', va='center', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 0.9)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f"Vocabulary Overlap: NLTK vs spaCy (on {len(texts[:10000])} tweets)", fontsize=13, fontweight='bold')
    ax.legend(handles=[c1, c2], loc='lower center', fontsize=11)
    plt.tight_layout()
    plt.savefig("plots/vocabulary_venn_diagram.png", dpi=150)
    plt.close()

    # Plot 11: Stemming vs Lemmatization Word Comparison Table
    sample_words = ["running", "foxes", "jumping", "are", "better", "went", "flies", "dogs"]
    stem_lem_res = stem_and_lemmatize(sample_words)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('tight')
    ax.axis('off')
    table_data = []
    for i, w in enumerate(sample_words):
        table_data.append([
            w,
            stem_lem_res["porter_stems"][i],
            stem_lem_res["snowball_stems"][i],
            stem_lem_res["lemmatized_with_pos"][i]
        ])
    table = ax.table(cellText=table_data, colLabels=["Original", "Porter Stem", "Snowball Stem", "WordNet Lemmatizer"], loc='center')
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    plt.title("Stemming vs. Lemmatization Comparison Table", fontsize=14, fontweight='bold', pad=20)
    plt.savefig("plots/stemming_vs_lemmatization.png", dpi=150)
    plt.close()

    print("All 11 plots generated and saved inside 'plots/' folder!")

    # ---- Missing Deliverable 1: preprocessed_tweets.csv ----
    print("\nGenerating preprocessed_tweets.csv...")
    sample_1000 = texts[:1000]
    nltk_processed_1000 = [" ".join(nltk_preprocess(t)) for t in sample_1000]
    spacy_processed_1000 = [" ".join(spacy_preprocess(t, nlp)) for t in sample_1000]

    output_df = pd.DataFrame({
        "original_tweet": sample_1000,
        "nltk_preprocessed": nltk_processed_1000,
        "spacy_preprocessed": spacy_processed_1000
    })
    output_df.to_csv("preprocessed_tweets.csv", index=False, encoding="utf-8")
    print("preprocessed_tweets.csv saved with 1000 tweets.")

    # ---- Missing Deliverable 2: entities.json ----
    print("Generating entities.json...")
    import json
    all_entities = {}
    for i, t in enumerate(sample_1000[:500]):
        doc = nlp(t)
        ents = extract_named_entities(doc)
        if ents:
            all_entities[f"tweet_{i}"] = {
                "text": t[:100],
                "entities": [{"text": e[0], "label": e[1]} for e in ents]
            }
    with open("entities.json", "w", encoding="utf-8") as f:
        json.dump(all_entities, f, indent=2, ensure_ascii=False)
    print(f"entities.json saved with entities from {len(all_entities)} tweets.")

    print("\nAssignment 2 is now 100% complete and ready for submission!")

if __name__ == "__main__":
    run_benchmarks()

