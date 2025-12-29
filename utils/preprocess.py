import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()

    tokens = re.findall(r'\b[a-z]+\b', text)

    cleaned = [
        word for word in tokens
        if word not in stop_words
    ]

    return " ".join(cleaned)
