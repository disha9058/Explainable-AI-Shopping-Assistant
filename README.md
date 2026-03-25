# 🛍️ Explainable AI Shopping Assistant

> NLP-powered product Q&A system with Confidence Scoring and Explainable AI (XAI)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![NLTK](https://img.shields.io/badge/NLP-NLTK-green)

---

## 🎯 What This Project Does

Users can ask natural language questions like:
- *"Is this phone good for gaming?"*
- *"Which product has the best camera?"*
- *"Is the battery life worth the price?"*

The system:
1. **Detects intent** (gaming, camera, battery, display, price, build, storage)
2. **Retrieves relevant sentences** from product specs, descriptions, and reviews using TF-IDF + Cosine Similarity
3. **Generates a synthesised answer** from the top evidence
4. **Calculates a confidence score** (relevance × intent match × source coverage)
5. **Explains WHY** the answer was given — primary sources, matched keywords, score breakdown

---

## 🏗️ System Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│  Intent Detection   │  ← keyword matching → gaming / camera / battery / ...
└────────┬────────────┘
         │
    ▼
┌─────────────────────────────┐
│  Text Preprocessing (NLTK)  │  ← lowercase, stopword removal, tokenisation
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  TF-IDF Vectorisation       │  ← query + corpus → term-weighted sparse vectors
│  (sklearn, bigrams)         │
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  Cosine Similarity Ranking  │  ← score each sentence vs query
│  + Source Weighting         │  ← specs(1.25) > desc(1.0) > reviews(0.9)
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  Confidence Score           │  ← 50% relevance + 30% intent match + 20% coverage
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  Answer Synthesis           │  ← top 3 sentences assembled into readable answer
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  XAI Explanation Generator  │  ← reasons, source attribution, keyword evidence
└────────┬────────────────────┘
         │
    ▼
┌─────────────────────────────┐
│  Streamlit UI               │  ← Answer + Confidence bars + Explanation + Evidence
└─────────────────────────────┘
```

---

## 📁 Folder Structure

```
xai-shopping-assistant/
├── app.py              ← Streamlit UI (entry point)
├── model.py            ← Core AI/NLP engine (TF-IDF, retrieval, XAI)
├── utils.py            ← Text preprocessing utilities
├── requirements.txt    ← Python dependencies
├── README.md
└── data/
    └── products.json   ← Product dataset (descriptions, specs, reviews)
```

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/xai-shopping-assistant.git
cd xai-shopping-assistant
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 🧠 AI / Intelligence Layer — Detailed Explanation

### Intent Detection
Maps user queries to one of 7 intent categories using keyword scoring:
| Intent | Example Keywords |
|--------|-----------------|
| 🎮 Gaming | gaming, fps, lag, refresh rate, gpu |
| 📷 Camera | camera, megapixel, zoom, portrait, night mode |
| 🔋 Battery | battery, mah, fast charge, backup |
| 💰 Price | value, worth, budget, expensive |
| 🖥️ Display | amoled, resolution, brightness, hdr |
| 💾 Storage | ram, gb, ufs, expandable |
| 🏗️ Build | titanium, ip68, durability, design |

### TF-IDF Vectorisation
- Uses **unigrams + bigrams** (`ngram_range=(1,2)`) to capture phrases like *"fast charging"*
- `sublinear_tf=True` dampens very frequent terms
- Fitted once at startup (cached via `@st.cache_resource`)

### Cosine Similarity + Source Weighting
Each sentence is scored against the query vector:
```
weighted_score = cosine_similarity(query, sentence) × source_weight
```
- **Specs**: weight 1.25 (factual, high trust)
- **Description**: weight 1.00 (baseline)
- **Reviews**: weight 0.90 (subjective, slight penalty)

### Confidence Score Formula
```
Confidence = 0.50 × Relevance + 0.30 × Intent_Match + 0.20 × Coverage

Relevance    = mean(top-3 weighted scores) × 2.8, capped at 1.0
Intent_Match = fraction of intent keywords found in retrieved evidence
Coverage     = unique source types in evidence / 3
```

### XAI Explanation (3 Reasons)
1. **Intent Reason** — which intent was detected and which keywords triggered it
2. **Source Reason** — which source contributed most (specs/description/reviews) and why
3. **Confidence Reason** — interpretation of the score with diagnostic info

---

## 📊 Sample Queries to Try

| Query | Expected Intent |
|-------|----------------|
| "Is this phone good for gaming?" | 🎮 Gaming |
| "How is the camera for night photography?" | 📷 Camera |
| "Does the battery last a full day?" | 🔋 Battery |
| "Is it worth buying at this price?" | 💰 Price |
| "How bright is the display outdoors?" | 🖥️ Display |
| "Is the build quality premium?" | 🏗️ Build |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| NLP / Vectorisation | scikit-learn (TF-IDF, Cosine Similarity) |
| Text Preprocessing | NLTK (tokenisation, stopwords, stemming) |
| Data Handling | pandas, numpy |
| UI | Streamlit |

---

## 💡 Resume Talking Points

- **"Built a retrieval-based NLP system using TF-IDF vectorisation and cosine similarity to answer product queries from multi-source corpora (specs, descriptions, reviews)"**
- **"Implemented an Explainable AI layer generating confidence scores (composite of relevance, intent match, and source coverage) and human-readable reasoning for each answer"**
- **"Designed a multi-intent detection pipeline using keyword-based scoring across 7 product-query intent categories"**
- **"Delivered results through a Streamlit dashboard with source attribution, evidence highlighting, and a product comparison module"**

---

## 🔮 Future Improvements

- [ ] Swap TF-IDF with sentence-transformers (SBERT) for semantic similarity
- [ ] Add BERT-based intent classification
- [ ] Integrate real product APIs (Amazon, Flipkart)
- [ ] Expand dataset with scraped reviews
- [ ] Add abstractive answer generation with a small LLM

---

*Built as a resume-ready AI/ML portfolio project demonstrating NLP, information retrieval, and Explainable AI.*
