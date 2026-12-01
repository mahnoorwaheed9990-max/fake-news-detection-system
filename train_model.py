"""
Train a fake-news classifier from the combined Hugging Face dataset.

Preferred input:
    data/RealFakeNews.csv with columns: text, label (REAL / FAKE)

Alternative input:
    data/Fake.csv and data/True.csv, each with a 'text' column.
"""
import os
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import shuffle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

def clean_text(value):
    value = str(value)
    value = re.sub(r"http\\S+|www\\.\\S+", " ", value)
    value = re.sub(r"[^A-Za-z\\s]", " ", value)
    return re.sub(r"\\s+", " ", value).strip().lower()

combined_path = os.path.join(DATA_DIR, "RealFakeNews.csv")
fake_path = os.path.join(DATA_DIR, "Fake.csv")
real_path = os.path.join(DATA_DIR, "True.csv")

if os.path.exists(combined_path):
    print("Loading RealFakeNews.csv...")
    data = pd.read_csv(combined_path, usecols=["text", "label"])
    data = data.rename(columns={"label": "label"})
    data["label"] = data["label"].astype(str).str.upper().str.strip()
    data = data[data["label"].isin(["FAKE", "REAL"])]
elif os.path.exists(fake_path) and os.path.exists(real_path):
    print("Loading Fake.csv and True.csv...")
    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)
    for name, frame in [("Fake.csv", fake), ("True.csv", real)]:
        if "text" not in frame.columns:
            raise SystemExit(f"{name} must contain a column named 'text'.")
    fake = fake[["text"]].dropna()
    real = real[["text"]].dropna()
    fake["label"] = "FAKE"
    real["label"] = "REAL"
    data = pd.concat([fake, real], ignore_index=True)
else:
    raise SystemExit(
        "Dataset files not found. First run: python download_dataset.py"
    )

data = data.dropna(subset=["text", "label"])
data["text"] = data["text"].map(clean_text)
data = data[data["text"].str.len() > 20]
data = data.drop_duplicates(subset=["text"])
if data["label"].nunique() != 2:
    raise SystemExit("Training data must contain both FAKE and REAL labels.")

data = shuffle(data, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english", max_df=0.85, ngram_range=(1, 2),
        max_features=100000, min_df=2, sublinear_tf=True
    )),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

print(f"Total usable articles: {len(data):,}")
print(f"Training on {len(X_train):,} articles...")
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("\\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
print("\\nClassification report:")
print(classification_report(y_test, predictions))
print("Confusion matrix (rows=true labels, columns=predicted labels):")
print(confusion_matrix(y_test, predictions, labels=["FAKE", "REAL"]))

joblib.dump(model, os.path.join(MODEL_DIR, "fake_news_model.joblib"))
print("\\nSaved model to model/fake_news_model.joblib")
