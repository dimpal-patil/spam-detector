from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle
import os
import re

MODEL_PATH = "/tmp/spam_ml_model.pkl"

# Known spam keywords for rule-based bootstrap
SPAM_KEYWORDS = [
    "winner", "won", "prize", "claim", "free", "click here", "urgent",
    "act now", "limited time", "congratulations", "lottery", "million dollars",
    "bank account", "wire transfer", "nigerian", "inheritance", "password",
    "verify your account", "suspended", "unusual activity", "viagra", "cialis",
    "cheap", "discount", "buy now", "order now", "unsubscribe", "opt out",
    "make money", "work from home", "earn cash", "double your", "risk free"
]


def _preprocess(text: str) -> str:
    """Clean text for ML model."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\d+', ' num ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return text.strip()


def rule_based_score(text: str) -> float:
    """Quick keyword-based spam score (0.0–1.0)."""
    text_lower = text.lower()
    hits = sum(1 for kw in SPAM_KEYWORDS if kw in text_lower)
    return min(hits / 5.0, 1.0)


def train_model(scans: list) -> None:
    """Train on historical scans from the database."""
    if len(scans) < 10:
        return

    texts, labels = [], []
    for s in scans:
        text = f"{s.get('subject','')} {s['body']}"
        texts.append(_preprocess(text))
        labels.append(1 if s["is_spam"] else 0)

    if len(set(labels)) < 2:
        return  # Need both classes to train

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=200)),
    ])
    clf.fit(texts, labels)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"✅ ML model retrained on {len(texts)} samples")


def predict(subject: str, body: str) -> dict:
    """Predict spam using trained ML model or rule-based fallback."""
    text = _preprocess(f"{subject} {body}".strip())

    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                clf = pickle.load(f)
            proba = clf.predict_proba([text])[0]
            is_spam = bool(proba[1] > 0.5)
            confidence = round(float(max(proba)), 4)
            return {
                "is_spam": is_spam,
                "confidence": confidence,
                "label": "SPAM" if is_spam else "HAM",
                "detector_used": "ml_model",
            }
        except Exception as e:
            print(f"ML model error: {e}")

    # Pure rule-based fallback
    score = rule_based_score(f"{subject} {body}")
    is_spam = score > 0.3
    return {
        "is_spam": is_spam,
        "confidence": round(0.5 + score * 0.4, 4),
        "label": "SPAM" if is_spam else "HAM",
        "detector_used": "rule_based",
    }