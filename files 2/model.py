"""
Product Recommendation Engine
Collaborative Filtering: User-User similarity + SVD Matrix Factorisation
Dataset: Amazon Product Reviews (small subset for demo)
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. LOAD & CLEAN DATA
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load Amazon reviews CSV.
    Expected columns: userId, productId, rating, productName (optional)

    You can download the dataset from:
    https://www.kaggle.com/datasets/arhamrumi/amazon-product-reviews
    Rename columns to: userId, productId, rating
    """
    df = pd.read_csv(filepath)

    # Rename columns if needed (adjust to match your CSV headers)
    df.columns = df.columns.str.strip().str.lower()
    rename_map = {
        "user_id":    "userId",
        "userid":     "userId",
        "product_id": "productId",
        "asin":       "productId",
        "overall":    "rating",
    }
    df.rename(columns=rename_map, inplace=True)

    # Keep only needed columns
    required = ["userId", "productId", "rating"]
    df = df[required].dropna()

    # Filter: keep users with at least 5 ratings, products with at least 10 ratings
    # This removes noise and reduces sparsity
    user_counts    = df["userId"].value_counts()
    product_counts = df["productId"].value_counts()

    df = df[df["userId"].isin(user_counts[user_counts >= 5].index)]
    df = df[df["productId"].isin(product_counts[product_counts >= 10].index)]

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").dropna()
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]

    print(f"Dataset shape after filtering: {df.shape}")
    print(f"Unique users: {df['userId'].nunique()}")
    print(f"Unique products: {df['productId'].nunique()}")
    return df.reset_index(drop=True)


def load_demo_data() -> pd.DataFrame:
    """
    Built-in demo dataset so the app works without downloading anything.
    10 users × 15 products with realistic ratings.
    """
    np.random.seed(42)

    users = [f"User_{i}" for i in range(1, 21)]
    products = {
        "P001": "Wireless Bluetooth Headphones",
        "P002": "Laptop Stand Adjustable",
        "P003": "USB-C Hub 7-in-1",
        "P004": "Mechanical Keyboard",
        "P005": "Webcam 1080p HD",
        "P006": "Noise Cancelling Earbuds",
        "P007": "Monitor Light Bar",
        "P008": "Ergonomic Mouse",
        "P009": "Desk Organiser Set",
        "P010": "Portable SSD 1TB",
        "P011": "Smart LED Desk Lamp",
        "P012": "Phone Stand Holder",
        "P013": "Cable Management Kit",
        "P014": "Laptop Cooling Pad",
        "P015": "Wireless Charger 15W",
    }

    # Simulate sparse ratings (not every user rates every product)
    rows = []
    for user in users:
        # Each user rates 5-10 random products
        n_ratings = np.random.randint(5, 11)
        rated_products = np.random.choice(list(products.keys()), n_ratings, replace=False)
        for pid in rated_products:
            # Ratings cluster around user preference (some users rate high, some low)
            base = np.random.uniform(2.5, 5.0)
            rating = round(min(5, max(1, np.random.normal(base, 0.7))), 0)
            rows.append({"userId": user, "productId": pid, "rating": float(rating)})

    df = pd.DataFrame(rows)
    return df, products


# ─────────────────────────────────────────────
# 2. BUILD USER-ITEM MATRIX
# ─────────────────────────────────────────────

def build_user_item_matrix(df: pd.DataFrame):
    """
    Pivot the dataframe into a user × product matrix.
    Missing ratings are filled with 0 (unrated, not 'bad').

    Returns:
        matrix     : dense numpy array (users × products)
        user_index : dict mapping userId → row index
        item_index : dict mapping productId → col index
        pivot_df   : the pivot DataFrame (useful for display)
    """
    pivot_df = df.pivot_table(
        index="userId",
        columns="productId",
        values="rating"
    ).fillna(0)

    matrix     = pivot_df.values
    user_index = {user: idx for idx, user in enumerate(pivot_df.index)}
    item_index = {item: idx for idx, item in enumerate(pivot_df.columns)}

    print(f"User-item matrix shape: {matrix.shape}")
    print(f"Sparsity: {(matrix == 0).sum() / matrix.size * 100:.1f}% zeros")
    return matrix, user_index, item_index, pivot_df


# ─────────────────────────────────────────────
# 3. USER-USER COLLABORATIVE FILTERING
# ─────────────────────────────────────────────

def compute_user_similarity(matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between every pair of users.
    Result shape: (n_users, n_users)

    Cosine similarity = dot(u1, u2) / (||u1|| * ||u2||)
    Ranges from 0 (no overlap) to 1 (identical rating patterns).
    """
    sparse = csr_matrix(matrix)
    similarity = cosine_similarity(sparse)
    return similarity


def get_user_based_recommendations(
    target_user: str,
    matrix: np.ndarray,
    user_similarity: np.ndarray,
    user_index: dict,
    item_index: dict,
    top_n: int = 5,
    n_similar_users: int = 5
) -> list:
    """
    Recommend products to target_user based on what similar users rated highly.

    Algorithm:
    1. Find the top-N most similar users to target_user
    2. Collect products those similar users rated highly (>= 4)
    3. Exclude products the target_user has already rated
    4. Score remaining products by: similarity_weight × rating
    5. Return top recommendations sorted by score

    Returns list of (productId, score) tuples.
    """
    if target_user not in user_index:
        return []

    user_idx = user_index[target_user]

    # Step 1: Find similar users (exclude self)
    sim_scores = user_similarity[user_idx].copy()
    sim_scores[user_idx] = 0  # exclude self

    similar_user_indices = np.argsort(sim_scores)[::-1][:n_similar_users]

    # Step 2: Products the target user has already rated (to exclude)
    rated_items = set(np.where(matrix[user_idx] > 0)[0])

    # Step 3: Score unrated products using weighted sum
    item_scores = {}
    idx_to_item = {v: k for k, v in item_index.items()}

    for sim_user_idx in similar_user_indices:
        sim_weight = sim_scores[sim_user_idx]
        if sim_weight <= 0:
            continue
        for item_idx, rating in enumerate(matrix[sim_user_idx]):
            if rating > 0 and item_idx not in rated_items:
                pid = idx_to_item[item_idx]
                if pid not in item_scores:
                    item_scores[pid] = 0
                item_scores[pid] += sim_weight * rating

    # Step 4: Sort by score descending
    recommendations = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
    return recommendations[:top_n]


# ─────────────────────────────────────────────
# 4. SVD MATRIX FACTORISATION (via Surprise)
# ─────────────────────────────────────────────

def train_svd_model(df: pd.DataFrame):
    """
    Train SVD (Singular Value Decomposition) model using the Surprise library.

    SVD decomposes the user-item matrix R into:
        R ≈ U × Σ × V^T
    Where U = user latent factors, V = item latent factors.
    These latent factors capture hidden patterns (e.g. "tech lover", "budget buyer").

    Returns the trained SVD model and the full Surprise dataset.
    """
    reader = Reader(rating_scale=(1, 5))
    data   = Dataset.load_from_df(df[["userId", "productId", "rating"]], reader)

    model = SVD(
        n_factors=50,      # number of latent dimensions
        n_epochs=20,       # training iterations
        lr_all=0.005,      # learning rate
        reg_all=0.02,      # regularisation (prevents overfitting)
        random_state=42
    )

    # Cross-validate to check model quality (RMSE lower = better)
    results = cross_validate(model, data, measures=["RMSE", "MAE"], cv=3, verbose=False)
    print(f"SVD Cross-validation RMSE: {results['test_rmse'].mean():.3f}")
    print(f"SVD Cross-validation MAE:  {results['test_mae'].mean():.3f}")

    # Train final model on full dataset
    trainset = data.build_full_trainset()
    model.fit(trainset)
    return model, data


def get_svd_recommendations(
    target_user: str,
    model,
    df: pd.DataFrame,
    top_n: int = 5
) -> list:
    """
    Use the trained SVD model to predict ratings for all unrated products,
    then return the top-N highest predicted ratings.

    Returns list of (productId, predicted_rating) tuples.
    """
    all_products  = df["productId"].unique()
    rated_by_user = set(df[df["userId"] == target_user]["productId"].tolist())
    unrated       = [p for p in all_products if p not in rated_by_user]

    predictions = [(pid, model.predict(target_user, pid).est) for pid in unrated]
    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:top_n]


# ─────────────────────────────────────────────
# 5. CONTENT-BASED COLD START FALLBACK
# ─────────────────────────────────────────────

def get_popular_products(df: pd.DataFrame, top_n: int = 5) -> list:
    """
    Fallback for new users (cold-start problem):
    Return the most popular products by average rating × number of ratings.

    This is a simple but effective baseline when we have no user history.
    """
    stats = (
        df.groupby("productId")
        .agg(avg_rating=("rating", "mean"), n_ratings=("rating", "count"))
        .reset_index()
    )
    # Weighted score: bayesian average to avoid small-sample bias
    C = stats["avg_rating"].mean()   # global mean
    m = stats["n_ratings"].quantile(0.25)  # minimum votes threshold
    stats["score"] = (
        (stats["n_ratings"] / (stats["n_ratings"] + m)) * stats["avg_rating"]
        + (m / (stats["n_ratings"] + m)) * C
    )
    top = stats.sort_values("score", ascending=False).head(top_n)
    return list(zip(top["productId"], top["score"].round(2)))


# ─────────────────────────────────────────────
# QUICK TEST (run: python model.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Loading demo data ===")
    df, product_names = load_demo_data()
    print(df.head())

    print("\n=== Building user-item matrix ===")
    matrix, user_index, item_index, pivot_df = build_user_item_matrix(df)

    print("\n=== Computing user similarity ===")
    user_sim = compute_user_similarity(matrix)

    print("\n=== User-User CF Recommendations for User_1 ===")
    recs = get_user_based_recommendations("User_1", matrix, user_sim, user_index, item_index)
    for pid, score in recs:
        print(f"  {product_names.get(pid, pid)}: {score:.2f}")

    print("\n=== Training SVD Model ===")
    svd_model, _ = train_svd_model(df)

    print("\n=== SVD Recommendations for User_1 ===")
    svd_recs = get_svd_recommendations("User_1", svd_model, df)
    for pid, pred_rating in svd_recs:
        print(f"  {product_names.get(pid, pid)}: predicted rating {pred_rating:.2f}")

    print("\n=== Popular Products (cold-start fallback) ===")
    popular = get_popular_products(df)
    for pid, score in popular:
        print(f"  {product_names.get(pid, pid)}: {score:.2f}")
