import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# --- Configuration -----------------------------------------------------------
import argparse

DATA_PATH = "spam.csv"            # default name; can be overridden by CLI
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_FILE = os.path.join(MODEL_DIR, "spam_model.pkl")
VECT_FILE = os.path.join(MODEL_DIR, "vectorizer.pkl")

# --- Preprocessing helpers ---------------------------------------------------

def clean_text(text: str) -> str:
    """Basic text cleaning: lowercasing, removing punctuation and extra spaces."""
    # for a production system you might extend this with tokenization,
    # lemmatization, stopword removal etc.
    text = text.lower()
    # remove non-alphanumeric characters except whitespace
    text = "".join(ch for ch in text if ch.isalnum() or ch.isspace())
    # collapse multiple spaces
    return " ".join(text.split())

# --- Training routine --------------------------------------------------------

def main():
    # parse arguments
    parser = argparse.ArgumentParser(description="Train spam/ham classifier")
    parser.add_argument("--data", default=DATA_PATH,
                        help="path to csv file containing messages")
    args = parser.parse_args()
    data_file = args.data

    # verify dataset exists
    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"Dataset not found at '{data_file}'. Please place spam.csv in the project root "
            "or specify --data path.")

    # load dataset
    df = pd.read_csv(data_file, encoding="latin-1")

    # dataset columns: v1 = label, v2 = message
    df = df[["v1", "v2"]]
    df = df.rename(columns={"v1": "label", "v2": "text"})

    # clean text field
    df["text"] = df["text"].astype(str).apply(clean_text)

    X = df["text"]
    y = df["label"].map({"spam": 1, "ham": 0})  # binary encoding

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # pipeline with TF-IDF and MultinomialNB
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", MultinomialNB()),
    ])

    pipeline.fit(X_train, y_train)

    # evaluation on test set
    y_pred = pipeline.predict(X_test)
    print("Accuracy on test set:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # make sure model dir exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    # save pipeline (model) and vectorizer separately for clarity
    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(pipeline, f)

    # if someone needs the vectorizer independently, extract from pipeline
    vectorizer = pipeline.named_steps["tfidf"]
    with open(VECT_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved trained pipeline to {MODEL_FILE}")
    print(f"Saved TF-IDF vectorizer to {VECT_FILE}")


if __name__ == "__main__":
    main()
