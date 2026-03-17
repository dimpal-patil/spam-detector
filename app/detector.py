from transformers import pipeline
import os

# Cache dir so model is downloaded once and reused
CACHE_DIR = "/tmp/hf_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Global pipeline — loaded once when app starts
_classifier = None


def get_classifier():
    """Lazy-load the HuggingFace model (downloads once, cached after)."""
    global _classifier
    if _classifier is None:
        print("🤖 Loading HuggingFace spam model... (first run takes ~30 seconds)")
        _classifier = pipeline(
            "text-classification",
            model="mshenoda/roberta-spam",
            cache_dir=CACHE_DIR,
            truncation=True,
            max_length=512,
        )
        print("✅ Model loaded!")
    return _classifier


def detect_spam(subject: str, body: str) -> dict:
    """
    Detect if an email is spam using HuggingFace RoBERTa model.
    Returns: { is_spam, confidence, label, detector_used }
    """
    try:
        classifier = get_classifier()

        # Combine subject + body for better context
        text = f"{subject} {body}".strip() if subject else body
        # Truncate to avoid token limit issues
        text = text[:1000]

        result = classifier(text)[0]

        # mshenoda/roberta-spam returns LABEL_1 = spam, LABEL_0 = ham
        is_spam = result["label"] == "LABEL_1"
        confidence = round(result["score"], 4)

        return {
            "is_spam": is_spam,
            "confidence": confidence,
            "label": "SPAM" if is_spam else "HAM",
            "detector_used": "huggingface",
        }

    except Exception as e:
        print(f"⚠️ HuggingFace model error: {e}, falling back to ML model")
        # Return None to signal fallback needed
        return None