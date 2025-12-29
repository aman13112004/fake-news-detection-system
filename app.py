from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import requests
from utils.preprocess import clean_text

# ---------------- CONFIG ----------------
NEWS_API_KEY = "6ce829519ba04ce2836b52d64c764a23"
CONFIDENCE_THRESHOLD = 65

app = Flask(__name__)

# Load ML assets
model = pickle.load(open("model/model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

# ---------------- UTILS ----------------
def confidence_from_margin(margin):
    return round((1 / (1 + np.exp(-abs(margin)))) * 100, 2)

def wikipedia_verify(query):
    """
    Wikipedia = FACT authority
    """
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "%20")
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            if data.get("type") == "standard":
                return True, data.get("title"), data.get("extract")
        return False, None, None
    except Exception:
        return None, None, None

def newsapi_verify(query):
    """
    News API = CURRENT EVENTS ONLY
    """
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "language": "en",
        "pageSize": 5,
        "apiKey": NEWS_API_KEY
    }
    try:
        r = requests.get(url, params=params, timeout=5)
        data = r.json()
        if data.get("status") == "ok":
            return data["totalResults"] > 0, data["totalResults"]
        return False, 0
    except Exception:
        return None, 0

def is_general_fact(statement):
    """
    Detects scientific / general claims
    These MUST NOT rely on News API
    """
    fact_keywords = [
        "makes", "causes", "is", "are", "can",
        "cannot", "always", "never", "cures",
        "turns", "becomes"
    ]
    s = statement.lower()
    return any(k in s for k in fact_keywords)

def final_decision(statement, ml_pred, confidence, wiki_ok, news_ok):
    """
    FINAL AUTHORITY LOGIC (IMPORTANT)
    """

    # 1️⃣ Wikipedia overrides everything (facts)
    if wiki_ok is True:
        return "TRUE", max(confidence, 80), "Verified by Wikipedia"

    # 2️⃣ Scientific/general claims
    if is_general_fact(statement):
        if confidence >= CONFIDENCE_THRESHOLD:
            return "FALSE", confidence, "No scientific or factual verification found"
        return "UNCERTAIN", confidence, "Insufficient evidence for factual claim"

    # 3️⃣ News API only for current events
    if news_ok is True:
        return "TRUE", max(confidence, 70), "Reported by trusted news sources"

    # 4️⃣ Fallback to ML confidence
    if confidence >= CONFIDENCE_THRESHOLD:
        return "FALSE", confidence, "High confidence without verification"

    return "UNCERTAIN", confidence, "Low confidence and no verification"

# ---------------- WEB UI ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    statement = request.form["news"]

    cleaned = clean_text(statement)
    vector = tfidf.transform([cleaned])

    ml_pred = model.predict(vector)[0]
    margin = model.decision_function(vector)[0]
    confidence = confidence_from_margin(margin)

    wiki_ok, wiki_title, wiki_snippet = wikipedia_verify(statement)
    news_ok, article_count = newsapi_verify(statement)

    label, confidence, reason = final_decision(
        statement, ml_pred, confidence, wiki_ok, news_ok
    )

    return render_template(
        "index.html",
        prediction=label,
        confidence=confidence,
        reason=reason,
        wiki_snippet=wiki_snippet
    )

# ---------------- REST API ----------------
@app.route("/api/verify", methods=["POST"])
def api_verify():
    data = request.get_json()
    statement = data.get("statement", "")

    cleaned = clean_text(statement)
    vector = tfidf.transform([cleaned])

    ml_pred = model.predict(vector)[0]
    margin = model.decision_function(vector)[0]
    confidence = confidence_from_margin(margin)

    wiki_ok, wiki_title, wiki_snippet = wikipedia_verify(statement)
    news_ok, article_count = newsapi_verify(statement)

    label, confidence, reason = final_decision(
        statement, ml_pred, confidence, wiki_ok, news_ok
    )

    return jsonify({
        "statement": statement,
        "prediction": label,
        "confidence": confidence,
        "reason": reason,
        "wikipedia_verified": wiki_ok,
        "wikipedia_title": wiki_title,
        "wikipedia_snippet": wiki_snippet,
        "news_verified": news_ok,
        "news_article_count": article_count
    })

if __name__ == "__main__":
    app.run(debug=True)
