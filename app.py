"""
app.py — Streamlit UI for Explainable AI Shopping Assistant
Run: streamlit run app.py
"""

import json
import streamlit as st
from model import load_assistant
from utils import source_badge, score_to_color, score_to_label
def usd_to_inr(price_usd):
    return int(price_usd * 83)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XAI Shopping Assistant",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* --- Global --- */
    .main { padding-top: 1rem; }
    [data-testid="stSidebar"] { background-color: #0f172a; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* --- Cards --- */
    .card {
        background: #1e293b;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        border-left: 4px solid #6366f1;
    }
    .card-green  { border-left-color: #22c55e; }
    .card-amber  { border-left-color: #f59e0b; }
    .card-red    { border-left-color: #ef4444; }
    .card-purple { border-left-color: #a855f7; }
    .card-blue   { border-left-color: #3b82f6; }

    /* --- Evidence item --- */
    .evidence-item {
        background: #0f172a;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.92rem;
        line-height: 1.6;
    }

    /* --- Metric pill --- */
    .pill {
        display: inline-block;
        background: #334155;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.78rem;
        margin-right: 6px;
        color: #94a3b8;
    }

    /* --- Confidence bar container --- */
    .conf-bar-bg {
        background: #334155;
        border-radius: 999px;
        height: 12px;
        width: 100%;
        margin: 6px 0 12px 0;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 12px;
        border-radius: 999px;
        transition: width 0.4s ease;
    }

    /* --- Source tag --- */
    .src-specs       { color: #60a5fa; }
    .src-reviews     { color: #fbbf24; }
    .src-description { color: #a3e635; }

    /* --- Compare rank badge --- */
    .rank-1 { color: #ffd700; font-size: 1.3rem; }
    .rank-2 { color: #c0c0c0; font-size: 1.3rem; }
    .rank-3 { color: #cd7f32; font-size: 1.3rem; }

    h1, h2, h3, h4 { color: #f1f5f9; }
    p, li { color: #cbd5e1; }
    code { background: #334155 !important; color: #7dd3fc !important; }
    hr { border-color: #334155; }
</style>
""", unsafe_allow_html=True)


# ── Load model (cached so it only runs once) ──────────────────────────────────
@st.cache_resource(show_spinner="⚙️ Building TF-IDF index...")
def get_assistant():
    return load_assistant("products.json")

assistant = get_assistant()
product_names = assistant.get_product_names()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛍️ XAI Shopping Assistant")
    st.markdown("*NLP-powered product Q&A with Explainable AI*")
    st.divider()

    mode = st.radio(
        "**Mode**",
        ["🔍 Single Product Q&A", "⚖️ Compare Products"],
        index=0,
    )
    st.divider()

    st.markdown("### 💡 Example Questions")
    examples = [
        "Is this phone good for gaming?",
        "How is the camera quality?",
        "What is the battery life like?",
        "Is the display bright outdoors?",
        "Is it worth the price?",
        "How is the build quality?",
        "Does it charge fast?",
        "How much storage does it have?",
    ]
    for ex in examples:
        if st.button(f"› {ex}", key=ex, use_container_width=True):
            st.session_state["example_query"] = ex
            st.rerun()

    st.divider()
    st.markdown("### 🧠 How It Works")
    st.markdown("""
1. **Intent Detection** — keywords map your query to a topic (gaming, camera, etc.)
2. **TF-IDF Vectorisation** — query + corpus converted to term-weighted vectors
3. **Cosine Similarity** — top sentences ranked by relevance
4. **Confidence Scoring** — relevance + intent match + source diversity
5. **XAI Explanation** — reasons WHY the answer was selected
""")


# ── Helpers ───────────────────────────────────────────────────────────────────

def confidence_bar(score: float, label: str):
    color = score_to_color(score)
    pct   = int(score * 100)
    st.markdown(f"""
    <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
        <span style="color:#94a3b8; font-size:0.85rem;">{label}</span>
        <span style="color:{color}; font-weight:700; font-size:0.85rem;">{pct}%</span>
    </div>
    <div class="conf-bar-bg">
        <div class="conf-bar-fill" style="width:{pct}%; background:{color};"></div>
    </div>
    """, unsafe_allow_html=True)


def render_result(result: dict, show_product_header: bool = False):
    """Render a full query result: answer + confidence + XAI + evidence."""
    if "error" in result:
        st.error(result["error"])
        return

    conf       = result["confidence"]
    expl       = result["explanation"]
    overall    = conf["overall"]
    color      = score_to_color(overall)
    conf_label = score_to_label(overall)

    if show_product_header:
        st.markdown(            
            f"### 📱 {result['product']}  —  ₹{usd_to_inr(result['price']):,} "
            f"(~${result['price']})"
        )

    # ── Answer ────────────────────────────────────────────────────────────────
    st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
    st.markdown("#### 💬 Answer")
    st.markdown(result["answer"])
    st.markdown('</div>', unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 1])

    # ── Confidence ────────────────────────────────────────────────────────────
    with col_l:
        card_cls = "card-green" if overall >= 0.65 else ("card-amber" if overall >= 0.40 else "card-red")
        st.markdown(f'<div class="card {card_cls}">', unsafe_allow_html=True)
        st.markdown(f"#### 📊 Confidence — `{conf_label}`")
        confidence_bar(overall, "Overall")
        confidence_bar(conf["relevance"],    "Relevance")
        confidence_bar(conf["intent_match"], "Intent Match")
        confidence_bar(conf["coverage"],     "Source Coverage")

        # Source contributions
        if expl["source_contributions"]:
            st.markdown("**Source contributions:**")
            for src, val in expl["source_contributions"].items():
                css_cls = f"src-{src}"
                badge   = source_badge(src)
                st.markdown(
                    f'<span class="{css_cls}">{badge}</span> '
                    f'<span class="pill">{val:.2f}</span>',
                    unsafe_allow_html=True,
                )
        st.markdown('</div>', unsafe_allow_html=True)

    # ── XAI Explanation ───────────────────────────────────────────────────────
    with col_r:
        st.markdown('<div class="card card-purple">', unsafe_allow_html=True)
        st.markdown("#### 🧠 Why This Answer?")
        st.markdown(
            f'**Intent detected:** '
            f'<span style="color:#a78bfa">{expl["intent_detected"]}</span>',
            unsafe_allow_html=True,
        )
        if expl["keywords_matched"]:
            kws = " ".join(f'<span class="pill">{kw}</span>' for kw in expl["keywords_matched"])
            st.markdown(f"**Matched keywords:** {kws}", unsafe_allow_html=True)

        st.divider()
        for i, reason in enumerate(expl["reasons"], 1):
            st.markdown(f"**{i}.** {reason}")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Evidence ──────────────────────────────────────────────────────────────
    
        for i, ev in enumerate(result["evidence"], 1):
            src_badge = source_badge(ev["source"])
            score_pct = int(ev["weighted_score"] * 100)
            src_color = {"specs": "#60a5fa", "reviews": "#fbbf24", "description": "#a3e635"}.get(ev["source"], "#94a3b8")
            st.markdown(
                f"""
                <div class="evidence-item">
                    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                        <span style="color:{src_color}; font-size:0.8rem; font-weight:600;">
                            {src_badge}  #{i}
                        </span>
                        <span style="color:#64748b; font-size:0.78rem;">
                            similarity: <b style="color:{score_to_color(ev['weighted_score']*2.5)}">{score_pct}%</b>
                        </span>
                    </div>
                    {ev['highlighted']}
                </div>
                """,
                unsafe_allow_html=True,
            )


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown("# 🛍️ Explainable AI Shopping Assistant")
st.markdown(
    "*Ask any product question and get an AI-generated answer with full explainability — "
    "confidence scores, source attribution, and reasoning.*"
)
st.divider()

# Pre-fill from sidebar example buttons
default_q = st.session_state.pop("example_query", "")


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1: Single Product Q&A
# ══════════════════════════════════════════════════════════════════════════════
if mode == "🔍 Single Product Q&A":
    col1, col2 = st.columns([3, 2])
    with col1:
        question = st.text_input(
            "**Ask a question about a product**",
            value=default_q,
            placeholder="e.g. Is this phone good for gaming?",
        )
    with col2:
        selected_product = st.selectbox("**Select Product**", product_names)

    ask_btn = st.button("🔍 Get Answer", type="primary", use_container_width=True)

    if ask_btn and question.strip():
        with st.spinner("Analysing query..."):
            result = assistant.query(question, selected_product)
        render_result(result)

    elif ask_btn:
        st.warning("Please enter a question.")


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2: Compare Products
# ══════════════════════════════════════════════════════════════════════════════
else:
    question = st.text_input(
        "**Ask a question to compare products**",
        value=default_q,
        placeholder="e.g. Which phone has the best camera?",
    )
    selected_products = st.multiselect(
        "**Select products to compare**  (2–4 recommended)",
        product_names,
        default=product_names[:2],
    )

    compare_btn = st.button("⚖️ Compare", type="primary", use_container_width=True)

    if compare_btn and question.strip() and len(selected_products) >= 2:
        with st.spinner("Comparing products..."):
            ranked_results = assistant.compare(question, selected_products)

        st.markdown("### 🏆 Comparison Results  *(ranked by confidence)*")
        rank_icons = ["🥇", "🥈", "🥉"] + ["🔹"] * 10

        for rank, (pname, result) in enumerate(ranked_results.items(), 1):
            icon = rank_icons[rank - 1]
            conf_overall = result["confidence"]["overall"]
            with st.expander(
                f"{icon} **#{rank}  {pname}**  —  Confidence: {conf_overall*100:.0f}%",
                expanded=(rank == 1),
            ):
                render_result(result, show_product_header=True)

        # Summary comparison table
        st.divider()
        st.markdown("### 📋 Quick Comparison Summary")

        table_rows = []
        for pname, res in ranked_results.items():
            c = res["confidence"]
            e = res["explanation"]
            table_rows.append({
                "Product":        pname,
                "Price (₹)":      f"₹{usd_to_inr(res['price']):,}",
                "Confidence":     f"{c['overall']*100:.0f}%",
                "Relevance":      f"{c['relevance']*100:.0f}%",
                "Intent Match":   f"{c['intent_match']*100:.0f}%",
                "Coverage":       f"{c['coverage']*100:.0f}%",
                "Top Source":     max(e["source_contributions"], key=e["source_contributions"].get) if e["source_contributions"] else "—",
            })

        import pandas as pd
        st.dataframe(
            pd.DataFrame(table_rows).set_index("Product"),
            use_container_width=True,
        )

    elif compare_btn:
        if not question.strip():
            st.warning("Please enter a question.")
        elif len(selected_products) < 2:
            st.warning("Please select at least 2 products to compare.")


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center; color:#475569; font-size:0.8rem;'>"
    "XAI Shopping Assistant · TF-IDF + Cosine Similarity + Explainable AI · "
    "Built with Python, scikit-learn, NLTK, Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
