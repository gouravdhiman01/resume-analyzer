"""
Run during Render build to pre-download NLTK data.
If this fails the app still works (falls back to regex tokenizer).
"""
import nltk, os

DATA_DIR = os.path.join(os.path.expanduser("~"), "nltk_data")
os.makedirs(DATA_DIR, exist_ok=True)

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(pkg, download_dir=DATA_DIR, quiet=True)
        print(f"  ✓ {pkg}")
    except Exception as e:
        print(f"  ✗ {pkg}: {e}")

print("NLTK setup complete.")
