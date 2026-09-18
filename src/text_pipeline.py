import re
import pandas as pd
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

stop_words = set(stopwords.words('english'))

NEGATION_WORDS = {"not", "no", "nor", "never", "cannot", "cant", "wasnt", "isnt", "arent", "dont", "didnt", "wont"}

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if (w not in stop_words or w in NEGATION_WORDS) and len(w) > 1]
    return ' '.join(tokens)

def load_and_prepare(csv_path="data/phq9_translated.csv"):
    df = pd.read_csv(csv_path)

    # Dedup (in case this csv still has raw duplicates from before the earlier dedup step)
    df = df.drop_duplicates(subset=['Sentence']).reset_index(drop=True)

    df['Sentence_clean'] = df['Sentence_EN'].apply(clean_text)

    # Drop rows that became empty after cleaning
    df = df[df['Sentence_clean'].str.strip() != ''].reset_index(drop=True)

    df['label'] = df['Severity Level'].map({'Not Depressed': 0, 'Depressed': 1})

    tfidf = TfidfVectorizer(max_features=3000, min_df=2, max_df=0.95)
    X_text = tfidf.fit_transform(df['Sentence_clean'])
    y_text = df['label']

    return X_text, y_text, tfidf, df

if __name__ == "__main__":
    X_text, y_text, tfidf, df = load_and_prepare()
    print("X_text shape:", X_text.shape)
    print("\ny_text distribution:")
    print(y_text.value_counts())