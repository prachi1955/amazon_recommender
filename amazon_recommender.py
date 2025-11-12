# amazon_recommender.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------
# 1. Simulated User-Item Rating Data
# -------------------------------------------------
# Each row = user, each column = product rating (1–5)
data = {
    "User": ["Prachi", "Pranya", "Vinayak", "Subhi", "Purva"],
    "Laptop": [5, 4, np.nan, 2, 3],
    "Headphones": [4, np.nan, 4, 3, 5],
    "Keyboard": [np.nan, 4, 3, 5, 2],
    "Smartwatch": [2, 3, 5, 4, np.nan],
    "Mouse": [3, 5, 4, np.nan, 4]
}

df = pd.DataFrame(data).set_index("User")

# -------------------------------------------------
# 2. Compute Similarity Matrix
# -------------------------------------------------
# Fill NaN with mean user ratings for computation
df_filled = df.T.fillna(df.mean(axis=1)).T
similarity_matrix = pd.DataFrame(
    cosine_similarity(df_filled),
    index=df.index,
    columns=df.index
)

# -------------------------------------------------
# 3. Recommend Function
# -------------------------------------------------
def recommend_products(user_name, top_n=3):
    if user_name not in df.index:
        return ["User not found!"]
    
    # Get similar users
    user_similarities = similarity_matrix[user_name].sort_values(ascending=False)
    similar_users = user_similarities.index[1:3]  # Top 2 similar users

    # Find products user hasn't rated yet
    user_ratings = df.loc[user_name]
    unrated_products = user_ratings[user_ratings.isna()].index

    # Weighted average of similar users’ ratings for those products
    scores = {}
    for product in unrated_products:
        total_score, total_weight = 0, 0
        for other_user in similar_users:
            rating = df.loc[other_user, product]
            if not np.isnan(rating):
                weight = user_similarities[other_user]
                total_score += weight * rating
                total_weight += weight
        if total_weight > 0:
            scores[product] = total_score / total_weight

    # Sort by predicted score
    recommendations = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [prod for prod, score in recommendations[:top_n]]


# -------------------------------------------------
# 4. Streamlit UI
# -------------------------------------------------
st.set_page_config(page_title="Amazon-Style Recommender", layout="centered")

st.title("🛒 Amazon-Style Product Recommendation System")
st.write("Get personalized product suggestions using collaborative filtering!")

selected_user = st.selectbox("Select a user:", df.index)

if st.button("Get Recommendations"):
    recs = recommend_products(selected_user)
    if recs:
        st.success(f"Top recommendations for **{selected_user}**:")
        for i, r in enumerate(recs, start=1):
            st.write(f"{i}. ⭐ {r}")
    else:
        st.warning("No recommendations available!")

# Show raw data
with st.expander("View User-Item Ratings"):
    st.dataframe(df)
