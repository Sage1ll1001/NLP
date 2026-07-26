import os
import urllib.request

def download_file(url, destination):
    """
    Helper to download a file from a URL to a local destination.
    """
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    print(f"Downloading {url} to {destination}...")
    try:
        # Gutenberg blocks python standard User-Agent sometimes, so let's set a standard one.
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(destination, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        print("Success!")
    except Exception as e:
        print(f"Failed to download: {e}")

if __name__ == "__main__":
    print("=== NLP Assignments Dataset Downloader ===")
    
    # 1. Assignment 1: Gutenberg Text (Alice in Wonderland)
    download_file(
        "https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "Assignment_1_Python_Fundamentals/data/alice.txt"
    )
    
    # 2. Assignment 2: Sample Tweets CSV (using US Airline Sentiment subset or similar public mirror)
    download_file(
        "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
        "Assignment_2_Text_Preprocessing/data/tweets.csv"
    )
    
    # 3. Assignment 5: Tiny Shakespeare (for Text Generation)
    download_file(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "Assignment_5_RNN_LSTM/data/shakespeare.txt"
    )
    
    print("\nDataset downloads complete. Check your assignment directories under data/!")
