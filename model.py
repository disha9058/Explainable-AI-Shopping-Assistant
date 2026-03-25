"""
model.py — Core AI/NLP engine
Explainable AI Shopping Assistant

Pipeline:
  Query → Intent Detection → TF-IDF Vectorisation → Cosine Similarity Retrieval
       → Confidence Scoring → Answer Synthesis → XAI Explanation Generation
"""

import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import preprocess_text, get_sentences, flatten_specs, highlight_keywords


# ── Intent taxonomy ───────────────────────────────────────────────────────────
# Each intent has a keyword list and a display label.
# The system scores each intent by how many keywords appear in the user query.

INTENTS = {
    "gaming": {
        "keywords": [
            "gaming", "game", "games", "fps", "lag", "smooth", "refresh",
            "gpu", "graphics", "render", "frame rate", "esports", "pubg",
            "bgmi", "cod", "genshin", "throttle", "overheat",
        ],
        "label": "🎮 Gaming Performance",
        "answer_prefix": "Here's what we found about gaming performance",
    },
    "camera": {
        "keywords": [
            "camera", "photo", "picture", "megapixel", "mp", "selfie",
            "lens", "zoom", "video", "night mode", "portrait", "photograph",
            "shoot", "image quality", "aperture", "ois",
        ],
        "label": "📷 Camera Quality",
        "answer_prefix": "Here's what we found about camera capabilities",
    },
    "battery": {
        "keywords": [
            "battery", "charge", "charging", "mah", "battery life", "drain",
            "backup", "power", "endurance", "wired", "wireless", "fast charge",
        ],
        "label": "🔋 Battery Life & Charging",
        "answer_prefix": "Here's what we found about battery and charging",
    },
    "price": {
        "keywords": [
            "price", "cost", "cheap", "expensive", "value", "worth", "budget",
            "affordable", "money", "rupee", "dollar", "buy", "invest",
        ],
        "label": "💰 Price & Value",
        "answer_prefix": "Here's what we found about pricing and value",
    },
    "display": {
        "keywords": [
            "display", "screen", "amoled", "oled", "lcd", "resolution",
            "brightness", "color", "hdr", "refresh rate", "nits", "outdoor",
            "visibility", "panel",
        ],
        "label": "🖥️ Display Quality",
        "answer_prefix": "Here's what we found about the display",
    },
    "storage": {
        "keywords": [
            "storage", "memory", "ram", "gb", "space", "rom", "expandable",
            "internal", "ufs",
        ],
        "label": "💾 Storage & Memory",
        "answer_prefix": "Here's what we found about storage and memory",
    },
    "build": {
        "keywords": [
            "build", "design", "premium", "metal", "glass", "titanium",
            "weight", "size", "durability", "feel", "material",
            "frame", "waterproof", "ip68", "finish",
        ],
        "label": "🏗️ Build Quality & Design",
        "answer_prefix": "Here's what we found about build quality and design",
    },
    "general": {
        "keywords": [],
        "label": "🔍 General Query",
        "answer_prefix": "Here's a general overview",
    },
}

# How much to trust each source type (specs are factual, reviews are subjective)
SOURCE_WEIGHTS = {
    "specs":       1.25,
    "description": 1.00,
    "reviews":     0.90,
}


# ── Main model class ──────────────────────────────────────────────────────────

class ShoppingAssistant:
    """
    Retrieval-based QA system with Explainable AI layer.

    Attributes:
        products      : dict mapping product name → product dict
        vectorizer    : fitted TfidfVectorizer
        _corpus       : list of (sentence, product_name, source_type)
        _corpus_vecs  : sparse matrix of TF-IDF vectors for the corpus
    """

    def __init__(self, products_data: list):
        self.products = {p["name"]: p for p in products_data}
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams capture phrases like "fast charging"
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,    # log(1+tf) dampens very frequent terms
            max_features=8000,
        )
        self._corpus: list = []   # (sentence_str, product_name, source_label)
        self._corpus_vecs = None
        self._build_index()

    # ── Index building ────────────────────────────────────────────────────────

    def _build_index(self):
        """
        Flatten all product content into sentences, preprocess, and fit TF-IDF.
        Each sentence is stored with its product name and source type so we can
        filter and attribute later.
        """
        raw_texts = []

        for pname, product in self.products.items():
            # 1. Product description
            for sent in get_sentences(product.get("description", "")):
                self._corpus.append((sent, pname, "description"))
                raw_texts.append(preprocess_text(sent))

            # 2. Specifications (converted to prose sentences)
            spec_prose = flatten_specs(product.get("specs", {}))
            for sent in get_sentences(spec_prose):
                self._corpus.append((sent, pname, "specs"))
                raw_texts.append(preprocess_text(sent))

            # 3. User reviews
            for review in product.get("reviews", []):
                for sent in get_sentences(review):
                    self._corpus.append((sent, pname, "reviews"))
                    raw_texts.append(preprocess_text(sent))

        self.vectorizer.fit(raw_texts)
        self._corpus_vecs = self.vectorizer.transform(raw_texts)

    # ── Intent detection ──────────────────────────────────────────────────────

    def detect_intent(self, query: str) -> tuple:
        """
        Score each intent by keyword overlap with the query.
        Returns (intent_key, list_of_matched_keywords).
        """
        q_lower = query.lower()
        best_intent  = "general"
        best_score   = 0
        best_matches = []

        for intent_key, data in INTENTS.items():
            if intent_key == "general":
                continue
            matched = [kw for kw in data["keywords"] if kw in q_lower]
            # Weight by number of matches; tie-break by total keyword length (specificity)
            score = len(matched) + sum(len(kw) for kw in matched) * 0.01
            if score > best_score:
                best_score   = score
                best_intent  = intent_key
                best_matches = matched

        return best_intent, best_matches

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve_top_sentences(self, query: str, product_name: str, top_k: int = 6) -> list:
        """
        Compute cosine similarity between the query and every sentence in
        the corpus that belongs to `product_name`, then return the top-k.

        Each result dict:
            sentence       : original sentence string
            source         : "specs" | "description" | "reviews"
            raw_score      : plain cosine similarity (0–1)
            weighted_score : score × SOURCE_WEIGHTS[source]
        """
        processed_q  = preprocess_text(query)
        query_vec    = self.vectorizer.transform([processed_q])

        results = []
        for i, (sent, pname, source) in enumerate(self._corpus):
            if pname != product_name:
                continue
            raw   = float(cosine_similarity(query_vec, self._corpus_vecs[i])[0][0])
            w_src = SOURCE_WEIGHTS.get(source, 1.0)
            results.append({
                "sentence":       sent,
                "source":         source,
                "raw_score":      round(raw, 4),
                "weighted_score": round(raw * w_src, 4),
            })

        results.sort(key=lambda x: x["weighted_score"], reverse=True)
        return results[:top_k]

    # ── Confidence scoring ────────────────────────────────────────────────────

    def calculate_confidence(
        self,
        top_sentences: list,
        intent: str,
        intent_keywords: list,
    ) -> dict:
        """
        Confidence is a weighted composite of three sub-scores:

        1. Relevance   (50 %) — average weighted cosine similarity of top results
        2. Intent match(30 %) — fraction of detected intent keywords found in evidence
        3. Coverage    (20 %) — number of distinct sources (specs/desc/reviews) contributing

        Returns a dict with overall + breakdown.
        """
        if not top_sentences:
            return {"overall": 0.0, "relevance": 0.0, "intent_match": 0.0, "coverage": 0.0}

        # Sub-score 1: Relevance
        top3_scores = [s["weighted_score"] for s in top_sentences[:3]]
        relevance   = min(float(np.mean(top3_scores)) * 2.8, 1.0)   # scale & cap at 1.0

        # Sub-score 2: Intent keyword match in retrieved evidence
        if intent_keywords:
            combined_evidence = " ".join(s["sentence"].lower() for s in top_sentences)
            hits          = sum(1 for kw in intent_keywords if kw in combined_evidence)
            intent_match  = min(hits / len(intent_keywords), 1.0)
        else:
            intent_match  = relevance   # for general queries, fall back to relevance

        # Sub-score 3: Source diversity (coverage)
        unique_sources = len(set(s["source"] for s in top_sentences))
        coverage       = unique_sources / 3.0   # 3 possible source types

        overall = round(0.50 * relevance + 0.30 * intent_match + 0.20 * coverage, 3)

        return {
            "overall":      overall,
            "relevance":    round(relevance, 3),
            "intent_match": round(intent_match, 3),
            "coverage":     round(coverage, 3),
        }

    # ── Answer synthesis ──────────────────────────────────────────────────────

    def generate_answer(
        self,
        product_name: str,
        top_sentences: list,
        intent: str,
        intent_keywords: list,
    ) -> str:
        """
        Build a readable answer by combining the top 3 most relevant sentences,
        prioritising factual sources (specs > description > reviews).
        """
        if not top_sentences:
            return f"I could not find specific information about that for **{product_name}**."

        intent_label  = INTENTS[intent]["label"]
        prefix        = INTENTS[intent]["answer_prefix"]

        # Deduplicate and pick best 3
        seen  = set()
        picks = []
        for s in top_sentences:
            clean = s["sentence"].strip()
            if clean not in seen:
                seen.add(clean)
                picks.append(s)
            if len(picks) == 3:
                break

        bullets = "\n".join(f"• {p['sentence']}" for p in picks)
        return (
            f"**{prefix} for the {product_name}** ({intent_label}):\n\n"
            f"{bullets}"
        )

    # ── XAI explanation ───────────────────────────────────────────────────────

    def generate_explanation(
        self,
        intent: str,
        intent_keywords: list,
        top_sentences: list,
        confidence: dict,
    ) -> dict:
        """
        Generate three human-readable reasons explaining WHY this answer was produced.

        Also returns:
            source_contributions : per-source average weighted score
            intent_detected      : display label
            keywords_matched     : list of matched intent keywords
        """
        # Aggregate per-source scores
        source_scores: dict = {}
        for s in top_sentences:
            src = s["source"]
            source_scores.setdefault(src, []).append(s["weighted_score"])

        source_contributions = {
            src: round(float(np.mean(scores)), 3)
            for src, scores in source_scores.items()
        }

        reasons = []

        # ── Reason 1: Intent detected ─────────────────────────────────────────
        if intent != "general" and intent_keywords:
            kw_str = ", ".join(f"`{kw}`" for kw in intent_keywords[:4])
            reasons.append(
                f"**Intent Detected — {INTENTS[intent]['label']}:** Your query contained "
                f"keywords {kw_str}, which mapped to this intent category."
            )
        else:
            reasons.append(
                "**General Query:** No strong intent keywords were detected, so the system "
                "performed a broad relevance search across all product content."
            )

        # ── Reason 2: Primary source ──────────────────────────────────────────
        source_name_map = {
            "specs":       "technical specifications",
            "description": "product description",
            "reviews":     "user reviews",
        }
        if source_contributions:
            best_src = max(source_contributions, key=source_contributions.get)
            best_val = source_contributions[best_src]
            reasons.append(
                f"**Primary Source — {source_name_map[best_src].title()}:** "
                f"This source contributed the most relevant information "
                f"(avg similarity score: **{best_val:.2f}**). "
                f"{'Specifications carry higher trust weight as they are factual.' if best_src == 'specs' else ''}"
                f"{'User reviews reflect real-world experience.' if best_src == 'reviews' else ''}"
            )

        # ── Reason 3: Confidence interpretation ───────────────────────────────
        conf = confidence["overall"]
        if conf >= 0.65:
            reasons.append(
                f"**High Confidence ({conf*100:.0f}%):** Strong, consistent evidence found "
                f"across {len(source_contributions)} source(s). "
                f"Relevance score {confidence['relevance']*100:.0f}%, "
                f"intent match {confidence['intent_match']*100:.0f}%."
            )
        elif conf >= 0.40:
            reasons.append(
                f"**Moderate Confidence ({conf*100:.0f}%):** Relevant information found, "
                f"but coverage is limited. "
                f"Consider rephrasing with more specific terms for a sharper answer."
            )
        else:
            reasons.append(
                f"**Low Confidence ({conf*100:.0f}%):** Limited relevant content found "
                f"for this query. The product may not have detailed information on this topic, "
                f"or try rephrasing your question."
            )

        return {
            "reasons":              reasons,
            "source_contributions": source_contributions,
            "intent_detected":      INTENTS[intent]["label"],
            "keywords_matched":     intent_keywords,
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def query(self, question: str, product_name: str) -> dict:
        """
        Full pipeline for a single product query.

        Returns:
            product       : product name
            query         : original question
            intent        : intent key
            answer        : synthesised answer string
            confidence    : dict with overall + sub-scores
            explanation   : XAI explanation dict
            evidence      : top 4 retrieved sentences with scores
            price         : product price for display
        """
        if product_name not in self.products:
            return {"error": f"Product '{product_name}' not found."}

        intent, intent_kws  = self.detect_intent(question)
        top_sents           = self.retrieve_top_sentences(question, product_name, top_k=8)
        confidence          = self.calculate_confidence(top_sents, intent, intent_kws)
        answer              = self.generate_answer(product_name, top_sents, intent, intent_kws)
        explanation         = self.generate_explanation(intent, intent_kws, top_sents, confidence)

        # Highlight intent keywords in evidence sentences for display
        evidence_display = []
        for s in top_sents[:4]:
            evidence_display.append({
                **s,
                "highlighted": highlight_keywords(s["sentence"], intent_kws),
            })

        return {
            "product":     product_name,
            "query":       question,
            "intent":      intent,
            "answer":      answer,
            "confidence":  confidence,
            "explanation": explanation,
            "evidence":    evidence_display,
            "price":       self.products[product_name].get("price", "N/A"),
        }

    def compare(self, question: str, product_names: list) -> dict:
        """
        Run the same query against multiple products and return ranked results.
        Ranked by overall confidence (descending).
        """
        results = {}
        for pname in product_names:
            if pname in self.products:
                results[pname] = self.query(question, pname)

        # Sort by confidence
        ranked = dict(
            sorted(results.items(), key=lambda x: x[1]["confidence"]["overall"], reverse=True)
        )
        return ranked

    def get_product_names(self) -> list:
        return list(self.products.keys())

    def get_product_price(self, name: str) -> int:
        return self.products.get(name, {}).get("price", 0)


# ── Loader helper ─────────────────────────────────────────────────────────────

def load_assistant(data_path: str = "data/products.json") -> ShoppingAssistant:
    """Load products from JSON and return a ready-to-use ShoppingAssistant."""
    with open(data_path, "r") as f:
        products = json.load(f)
    return ShoppingAssistant(products)
