"""
utils.py — Text preprocessing and helper utilities
Explainable AI Shopping Assistant

NLTK is used when available; falls back to built-in implementations
so the code works even before `pip install` is complete.
"""

import re

# ── NLTK with graceful fallback ───────────────────────────────────────────────
_NLTK_OK = False
try:
    import nltk
    for _pkg in ["punkt", "stopwords", "punkt_tab"]:
        try:
            nltk.download(_pkg, quiet=True)
        except Exception:
            pass
    from nltk.corpus import stopwords as _nltk_sw
    from nltk.tokenize import sent_tokenize as _nltk_sent, word_tokenize as _nltk_word
    from nltk.stem import PorterStemmer as _PS
    _STEMMER = _PS()
    _NLTK_STOP = set(_nltk_sw.words("english"))
    _NLTK_OK = True
except Exception:
    _STEMMER = None
    _NLTK_STOP = set()

# ── Built-in fallback stopwords (English) ────────────────────────────────────
_BUILTIN_STOPS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "it", "its", "this", "that", "these", "those", "i", "me", "my",
    "we", "our", "you", "your", "he", "his", "she", "her", "they", "their",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "than", "then", "so", "if", "as", "into",
}

# Words we deliberately keep even if they appear in stopword lists
_KEEP_WORDS = {
    "not", "no", "very", "best", "good", "bad", "better", "worse",
    "fast", "slow", "long", "short", "big", "small", "heavy", "light",
}

_STOP_WORDS = ((_NLTK_STOP if _NLTK_OK else set()) | _BUILTIN_STOPS) - _KEEP_WORDS


# ── Sentence tokeniser with fallback ─────────────────────────────────────────
def _sent_tokenize_fallback(text: str) -> list:
    """Regex-based sentence splitter used when NLTK is unavailable."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _word_tokenize_fallback(text: str) -> list:
    return text.split()


def _stem_fallback(word: str) -> str:
    """Tiny suffix-stripping stemmer (good enough as a fallback)."""
    for suffix in ("ing", "tion", "ness", "ment", "ly", "ed", "er", "est", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: -len(suffix)]
    return word


# ── Core text utilities ───────────────────────────────────────────────────────

def preprocess_text(text: str, stem: bool = False) -> str:
    """
    Clean + normalise text for TF-IDF vectorisation.
    Steps: lowercase → strip punctuation → tokenise → remove stopwords → (optional) stem
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokenise = _nltk_word if _NLTK_OK else _word_tokenize_fallback
    tokens   = tokenise(text)
    tokens   = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]

    if stem:
        if _NLTK_OK and _STEMMER:
            tokens = [_STEMMER.stem(t) for t in tokens]
        else:
            tokens = [_stem_fallback(t) for t in tokens]

    return " ".join(tokens)


def get_sentences(text: str, min_length: int = 25) -> list:
    """
    Split text into individual sentences, filtering out very short ones.
    Returns a list of clean sentence strings.
    """
    if not text:
        return []
    split = _nltk_sent if _NLTK_OK else _sent_tokenize_fallback
    raw   = split(text)
    return [s.strip() for s in raw if len(s.strip()) >= min_length]


def flatten_specs(specs: dict) -> str:
    """
    Convert a product specs dict into a readable sentence string.
    e.g. {"RAM": "12GB"} → "RAM: 12GB."
    """
    if not specs:
        return ""
    parts = [f"{k}: {v}" for k, v in specs.items()]
    return ". ".join(parts) + "."


def highlight_keywords(sentence: str, keywords: list) -> str:
    """
    Wrap matched keywords with **bold** markers for Streamlit markdown rendering.
    """
    if not keywords:
        return sentence
    for kw in sorted(keywords, key=len, reverse=True):   # longest first avoids partial overlaps
        pattern = re.compile(rf"\b({re.escape(kw)})\b", re.IGNORECASE)
        sentence = pattern.sub(r"**\1**", sentence)
    return sentence


def source_badge(source: str) -> str:
    """Return an emoji label for a source type."""
    return {"specs": "🔧 Specs", "description": "📄 Description", "reviews": "⭐ Reviews"}.get(source, source)


def score_to_color(score: float) -> str:
    """Map a 0–1 confidence score to a hex colour for UI display."""
    if score >= 0.65:
        return "#22c55e"   # green
    if score >= 0.40:
        return "#f59e0b"   # amber
    return "#ef4444"       # red


def score_to_label(score: float) -> str:
    """Return a human-readable confidence label."""
    if score >= 0.65:
        return "High Confidence"
    if score >= 0.40:
        return "Moderate Confidence"
    return "Low Confidence"
