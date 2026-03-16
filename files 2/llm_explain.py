"""
Role 3 — LLM Explanation Generator
Generates a friendly natural-language reason for every recommendation.

Uses google/flan-t5-base — free, ~250MB, runs on CPU, no API key needed.
Falls back to a rule-based template if the model fails or is too slow.
"""

from transformers import pipeline
import streamlit as st


# ─────────────────────────────────────────────
# LOAD MODEL (cached so it loads only once)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading LLM explanation model...")
def load_explainer():
    """
    Loads flan-t5-base once and caches it for the entire Streamlit session.
    First load: ~20-30 seconds (downloads ~250MB).
    Subsequent runs: instant (served from cache).
    """
    try:
        explainer = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=60,
            do_sample=False        # deterministic — same input = same output
        )
        return explainer, True     # (model, is_llm)
    except Exception as e:
        print(f"[llm_explain] Could not load LLM: {e}. Using rule-based fallback.")
        return None, False         # (None, is_llm=False)


# ─────────────────────────────────────────────
# SINGLE EXPLANATION
# ─────────────────────────────────────────────

def explain_one(
    recommended_product: str,
    liked_products: list,          # product NAMES the user rated 4 or 5
    score: float,
    explainer_model,               # the loaded pipeline (or None)
    is_llm: bool
) -> str:
    """
    Generate one natural-language explanation for a single recommendation.

    If LLM is available  → use flan-t5 prompt
    If LLM not available → use rule-based template (always works)
    """

    liked_str = ", ".join(liked_products[:3]) if liked_products else "several products"

    if is_llm and explainer_model is not None:
        # ── Prompt engineering ──────────────────────────────────────────
        # Keep the prompt short and clear.
        # flan-t5 works best with instruction-style prompts.
        prompt = (
            f"A customer liked: {liked_str}. "
            f"We recommend: {recommended_product}. "
            f"Write one short friendly sentence explaining why this recommendation fits their taste."
        )
        try:
            result = explainer_model(prompt)[0]["generated_text"].strip()
            # Sanity-check: if output is empty or too short, fall through to template
            if len(result) > 15:
                return result
        except Exception:
            pass  # fall through to template below

    # ── Rule-based fallback (always safe) ───────────────────────────────
    # Picks a varied template so not every card says the same thing.
    templates = [
        f"Because you liked {liked_products[0] if liked_products else 'similar items'}, you'll likely enjoy {recommended_product} too.",
        f"Customers who rated {liked_products[0] if liked_products else 'your favourites'} highly also loved {recommended_product}.",
        f"{recommended_product} pairs well with items you've already rated — a natural next pick.",
        f"Based on your interest in {liked_str}, {recommended_product} matches your taste profile.",
        f"Your ratings suggest you'd appreciate {recommended_product} — it fits your pattern perfectly.",
    ]
    import hashlib
    # Use the product name to pick a stable (non-random) template
    idx = int(hashlib.md5(recommended_product.encode()).hexdigest(), 16) % len(templates)
    return templates[idx]


# ─────────────────────────────────────────────
# BATCH EXPLANATIONS
# ─────────────────────────────────────────────

def explain_recommendations(
    recommendations: list,          # list of (productId, score) from SVD/CF
    user_liked_product_ids: list,   # productIds the user rated >= 4
    product_names: dict,            # {productId: "Product Name"}
    explainer_model,
    is_llm: bool
) -> list:
    """
    Generate explanations for a full ranked recommendation list.

    Returns list of dicts:
    [
        {
            "productId":   "P001",
            "name":        "Wireless Headphones",
            "score":       4.32,
            "explanation": "Because you liked the USB-C Hub..."
        },
        ...
    ]
    """
    # Resolve liked product IDs → human-readable names
    liked_names = [
        product_names.get(pid, pid)
        for pid in user_liked_product_ids[:3]   # top 3 is enough context
    ]

    results = []
    for pid, score in recommendations:
        rec_name    = product_names.get(pid, pid)
        explanation = explain_one(
            recommended_product=rec_name,
            liked_products=liked_names,
            score=score,
            explainer_model=explainer_model,
            is_llm=is_llm
        )
        results.append({
            "productId":   pid,
            "name":        rec_name,
            "score":       round(float(score), 2),
            "explanation": explanation
        })

    return results
