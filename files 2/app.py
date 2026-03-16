"""
Streamlit App — Product Recommendation Engine
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os

from model import (
    load_demo_data,
    load_data,
    build_user_item_matrix,
    compute_user_similarity,
    get_user_based_recommendations,
    train_svd_model,
    get_svd_recommendations,
    get_popular_products,
)
from llm_explain import load_explainer, explain_recommendations

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Product Recommendation Engine",
    page_icon="🛍️",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM STYLING
# ─────────────────────────────────────────────

st.markdown("""
<style>
  .rec-card {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
  }
  .rec-title { font-size: 15px; font-weight: 600; color: #1a1a1a; }
  .rec-score { font-size: 13px; color: #555; }
  .badge {
    display: inline-block;
    background: #e8f5e9;
    color: #2e7d32;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 12px;
    font-weight: 500;
  }
  .star { color: #f9a825; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD & CACHE DATA / MODELS
# ─────────────────────────────────────────────

@st.cache_data
def get_data(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        product_names = {pid: pid for pid in df["productId"].unique()} if "productId" in df.columns else {}
        return df, product_names
    else:
        return load_demo_data()


@st.cache_resource
def get_models(df):
    matrix, user_index, item_index, pivot_df = build_user_item_matrix(df)
    user_sim = compute_user_similarity(matrix)
    svd_model, _ = train_svd_model(df)
    return matrix, user_index, item_index, pivot_df, user_sim, svd_model


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("---")

data_source = st.sidebar.radio(
    "Data source",
    ["Use built-in demo data", "Upload my own CSV"],
    index=0
)

uploaded_file = None
if data_source == "Upload my own CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV (columns: userId, productId, rating)",
        type=["csv"]
    )
    if uploaded_file is None:
        st.sidebar.info("Upload a CSV to continue, or switch to demo data.")

top_n = st.sidebar.slider("Number of recommendations", 3, 10, 5)
method = st.sidebar.selectbox(
    "Recommendation method",
    ["SVD Matrix Factorisation", "User-User Collaborative Filtering", "Both (compare)"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Methods explained:**
- **SVD** — learns hidden latent features (more accurate)
- **User-User CF** — finds users with similar taste (more intuitive)
""")

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI Explanations")
enable_llm = st.sidebar.toggle(
    "Enable LLM explanations",
    value=False,
    help="Uses google/flan-t5-base to explain each recommendation. First load takes ~30s."
)
if enable_llm:
    st.sidebar.caption("First run downloads ~250MB model. Subsequent runs are instant.")


# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────

st.title("🛍️ Product Recommendation Engine")
st.caption("Collaborative Filtering · SVD Matrix Factorisation · LLM Explanations · Built with Python + Streamlit")
st.markdown("---")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

with st.spinner("Loading data..."):
    try:
        df, product_names = get_data(uploaded_file if data_source == "Upload my own CSV" else None)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

# ─────────────────────────────────────────────
# TRAIN MODELS
# ─────────────────────────────────────────────

with st.spinner("Training models (this takes ~10 seconds on first run)..."):
    try:
        matrix, user_index, item_index, pivot_df, user_sim, svd_model = get_models(df)
    except Exception as e:
        st.error(f"Error training models: {e}")
        st.stop()

# ─────────────────────────────────────────────
# LOAD LLM (only if user enabled it)
# ─────────────────────────────────────────────

explainer_model, is_llm = (None, False)
if enable_llm:
    explainer_model, is_llm = load_explainer()
    if is_llm:
        st.sidebar.success("LLM ready")
    else:
        st.sidebar.warning("LLM unavailable — using smart templates")

# ─────────────────────────────────────────────
# DATASET OVERVIEW
# ─────────────────────────────────────────────

st.subheader("📊 Dataset Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total ratings",   f"{len(df):,}")
col2.metric("Unique users",    f"{df['userId'].nunique():,}")
col3.metric("Unique products", f"{df['productId'].nunique():,}")
col4.metric("Avg rating",      f"{df['rating'].mean():.2f} ⭐")

with st.expander("See raw data sample"):
    display_df = df.copy()
    if product_names and list(product_names.values())[0] != list(product_names.keys())[0]:
        display_df["productName"] = display_df["productId"].map(product_names)
    st.dataframe(display_df.head(20), use_container_width=True)

# ─────────────────────────────────────────────
# RATING DISTRIBUTION CHART
# ─────────────────────────────────────────────

st.markdown("**Rating distribution**")
rating_counts = df["rating"].value_counts().sort_index()
chart_data = pd.DataFrame({
    "Rating": [f"{'⭐' * int(r)} ({int(r)})" for r in rating_counts.index],
    "Count": rating_counts.values
})
st.bar_chart(chart_data.set_index("Rating"))

st.markdown("---")

# ─────────────────────────────────────────────
# USER SELECTION
# ─────────────────────────────────────────────

st.subheader("🎯 Get Personalised Recommendations")

all_users    = sorted(df["userId"].unique().tolist())
target_user  = st.selectbox("Select a user", ["-- select --"] + all_users)

if target_user == "-- select --":
    st.info("Select a user above to see their personalised recommendations.")
    st.markdown("---")

    # Show popular products as default
    st.subheader("🔥 Most Popular Products (for new users)")
    popular = get_popular_products(df, top_n=top_n)
    for rank, (pid, score) in enumerate(popular, 1):
        name = product_names.get(pid, pid)
        stars = "⭐" * round(score)
        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-title">#{rank} &nbsp; {name}</div>
            <div class="rec-score">{stars} &nbsp; Popularity score: {score:.2f} &nbsp;
            <span class="badge">Trending</span></div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────
# SHOW USER HISTORY
# ─────────────────────────────────────────────

user_history = df[df["userId"] == target_user].sort_values("rating", ascending=False)
with st.expander(f"📋 {target_user}'s rating history ({len(user_history)} products)"):
    display = user_history.copy()
    display["productName"] = display["productId"].map(product_names).fillna(display["productId"])
    display["stars"] = display["rating"].apply(lambda r: "⭐" * int(r))
    st.dataframe(
        display[["productName", "rating", "stars"]].reset_index(drop=True),
        use_container_width=True
    )

st.markdown("---")

# ─────────────────────────────────────────────
# GENERATE RECOMMENDATIONS
# ─────────────────────────────────────────────

st.subheader(f"✨ Recommendations for {target_user}")

# Collect products this user rated >= 4 (their "liked" list for the LLM)
user_liked_ids = df[
    (df["userId"] == target_user) & (df["rating"] >= 4)
]["productId"].tolist()


def render_recs(recs, label, score_label="Score"):
    """
    Render recommendation cards.
    If LLM explanations are enabled, fetches explanations and shows them
    beneath each card in a styled blockquote.
    """
    if not recs:
        st.warning(f"Not enough data to generate {label} recommendations.")
        return

    # ── Generate LLM explanations for the whole batch at once ──────────
    if enable_llm:
        with st.spinner("Generating AI explanations..."):
            explained = explain_recommendations(
                recommendations=recs,
                user_liked_product_ids=user_liked_ids,
                product_names=product_names,
                explainer_model=explainer_model,
                is_llm=is_llm
            )
    else:
        # No explanations — build same structure without calling LLM
        explained = [
            {"productId": pid, "name": product_names.get(pid, pid),
             "score": round(float(score), 2), "explanation": None}
            for pid, score in recs
        ]

    # ── Render each card ────────────────────────────────────────────────
    for rank, item in enumerate(explained, 1):
        name      = item["name"]
        score     = item["score"]
        reason    = item["explanation"]
        bar_width = min(int((score / 5) * 100), 100)

        explanation_html = ""
        if reason:
            explanation_html = f"""
            <div style="
                margin-top: 8px;
                padding: 8px 12px;
                background: #f0f7ff;
                border-left: 3px solid #1976d2;
                border-radius: 0 6px 6px 0;
                font-size: 13px;
                color: #1a3a5c;
                font-style: italic;
            ">
                🤖 {reason}
            </div>"""

        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-title">#{rank} &nbsp; {name}</div>
            <div class="rec-score">
                {score_label}: <strong>{score:.2f}</strong> &nbsp;
                <span class="badge">{label}</span>
            </div>
            <div style="background:#e0e0e0;border-radius:4px;height:5px;margin-top:6px;">
                <div style="background:#4caf50;width:{bar_width}%;height:5px;border-radius:4px;"></div>
            </div>
            {explanation_html}
        </div>
        """, unsafe_allow_html=True)


if method == "SVD Matrix Factorisation":
    recs = get_svd_recommendations(target_user, svd_model, df, top_n=top_n)
    render_recs(recs, "SVD", score_label="Predicted rating")

elif method == "User-User Collaborative Filtering":
    recs = get_user_based_recommendations(
        target_user, matrix, user_sim, user_index, item_index, top_n=top_n
    )
    render_recs(recs, "User-CF", score_label="CF score")

else:  # Both
    col_svd, col_cf = st.columns(2)

    with col_svd:
        st.markdown("**SVD Matrix Factorisation**")
        svd_recs = get_svd_recommendations(target_user, svd_model, df, top_n=top_n)
        render_recs(svd_recs, "SVD", score_label="Pred. rating")

    with col_cf:
        st.markdown("**User-User Collaborative Filtering**")
        cf_recs = get_user_based_recommendations(
            target_user, matrix, user_sim, user_index, item_index, top_n=top_n
        )
        render_recs(cf_recs, "User-CF", score_label="CF score")

# ─────────────────────────────────────────────
# SIMILAR USERS PANEL
# ─────────────────────────────────────────────

st.markdown("---")
st.subheader("👥 Most Similar Users")

if target_user in user_index:
    user_idx    = user_index[target_user]
    sim_scores  = user_sim[user_idx].copy()
    sim_scores[user_idx] = 0
    top_indices = np.argsort(sim_scores)[::-1][:5]
    idx_to_user = {v: k for k, v in user_index.items()}

    sim_data = []
    for idx in top_indices:
        sim_user  = idx_to_user[idx]
        sim_score = sim_scores[idx]
        n_common  = int(np.sum((matrix[user_idx] > 0) & (matrix[idx] > 0)))
        sim_data.append({
            "Similar user":    sim_user,
            "Similarity":      round(float(sim_score), 3),
            "Products in common": n_common
        })

    st.dataframe(pd.DataFrame(sim_data), use_container_width=True)

# ─────────────────────────────────────────────
# HOW IT WORKS EXPLAINER
# ─────────────────────────────────────────────

st.markdown("---")
with st.expander("🧠 How does this work?"):
    st.markdown("""
### Collaborative Filtering — two approaches

**User-User CF**
1. Build a user × product rating matrix
2. Compute cosine similarity between all users
3. Find the top-5 most similar users to you
4. Recommend products those users loved that you haven't seen
5. Score = similarity_weight × their_rating

**SVD (Matrix Factorisation)**
1. Decompose the rating matrix into latent factors: R ≈ U × Σ × Vᵀ
2. Each user and product gets a vector of hidden features (e.g. "prefers premium", "tech-focused")
3. Predicted rating = dot product of user vector and product vector
4. Fill in missing ratings and recommend highest predicted ones

**Cold-start fallback**
- New users with no history → show globally popular products using Bayesian average scoring

**LLM Explanation (Role 3)**
1. Takes the top-N recommended products + the user's 3 highest-rated products
2. Builds a natural-language prompt: *"User liked X, Y, Z. Recommend A. Explain why."*
3. Feeds it to google/flan-t5-base (free, runs locally)
4. Displays the generated explanation below each recommendation card
5. Falls back to smart rule-based templates if the LLM is unavailable

**Evaluation metric**
- RMSE (Root Mean Squared Error) — lower is better. Tells you how far off predictions are on average.
    """)

st.caption("Built with Python · scikit-learn · Surprise · flan-t5 · Streamlit | Diploma ML Project")
