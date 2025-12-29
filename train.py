import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from utils.preprocess import clean_text

# Load dataset
df = pd.read_csv("data/news.csv")

# Normalize column names
df = df.rename(columns={
    "Statement": "text",
    "Label": "label"
})

# Convert True/False → 1/0
df["label"] = df["label"].map({True: 1, False: 0})

# Preprocess
df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]

# TF-IDF (best config for this dataset)
tfidf = TfidfVectorizer(
    ngram_range=(1, 3),
    max_df=0.95,
    min_df=3,
    sublinear_tf=True,
    max_features=15000
)

X_vec = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model (modern replacement for Passive Aggressive)
model = SGDClassifier(
    loss="hinge",
    learning_rate="pa1",
    eta0=1.0,
    max_iter=4000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# Save model & vectorizer
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf.pkl", "wb"))
