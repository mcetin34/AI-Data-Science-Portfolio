from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fashion Recommendation System", layout="wide")
st.title("Fashion Recommendation System")
st.caption("E-Commerce | Weighted Rating | TF-IDF & Cosine Similarity")

model_path = Path(__file__).resolve().parents[1] / "models" / "fashion_recommendation_model.pkl"

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

if not model_path.is_file():
    st.warning("Model file missing. Copy fashion_recommendation_model.pkl into the models folder.")
    st.stop()

try:
    data = load_model(model_path, model_path.stat().st_mtime_ns)
    df = data["products"]
    rated_df = data["rated_products"]
    similarity = data["similarity"]
    if similarity.shape != (len(df), len(df)) or df.empty:
        raise ValueError("The product catalog and similarity matrix do not match.")
except Exception as error:
    st.error(f"Recommendation data could not be loaded: {error}")
    st.stop()

a, b, c = st.columns(3)
a.metric("Products", len(df))
b.metric("Brands", df["Brand Name"].nunique())
c.metric("Rated products", len(rated_df))
st.caption("Prices are historical dataset values in Indian rupees (INR), not live offers.")

popular_tab, similar_tab = st.tabs(["Popular products", "Similar products"])

with popular_tab:
    st.subheader("Top rated products")
    n = st.slider("Number of popular products", 1, min(20, len(rated_df)), 10, key="popular_n")
    top = rated_df.sort_values("Score", ascending=False).head(n)
    show = top[["Brand Name", "Product Info", "Product Ratings", "Number of ratings", "Score", "Selling Price", "Discount Rate", "Product URL"]].copy()
    show["Score"] = show["Score"].round(3)
    st.dataframe(show, hide_index=True)
    st.caption("Weighted ratings balance customer score with the number of reviews. Unrated products are excluded from this ranking.")

with similar_tab:
    st.subheader("Find similar products")
    selected = st.selectbox(
        "Select a product",
        range(len(df)),
        format_func=lambda i: f"{i} | {df.iloc[i]['Brand Name']} — {df.iloc[i]['Product Info']} (INR {df.iloc[i]['Selling Price']:.0f})"
    )
    product = df.iloc[selected]
    st.write(f"**Selected:** {product['Brand Name']} — {product['Product Info']}")
    st.metric("Selected product price (INR)", f"{product['Selling Price']:,.0f}")
    n = st.slider("Number of similar products", 1, min(20, len(df) - 1), 5, key="similar_n")

    scores = pd.Series(similarity[selected]).drop(selected)
    scores = scores[scores > 0].sort_values(ascending=False).head(n)
    if scores.empty:
        st.info("No similar product descriptions were found.")
    else:
        recommendations = df.iloc[scores.index].copy()
        recommendations["Similarity"] = scores.values
        columns = ["Brand Name", "Product Info", "Selling Price", "Product Ratings", "Similarity", "Product URL"]
        st.dataframe(recommendations[columns].round({"Similarity": 3}), hide_index=True)
    st.caption("Similarity compares product descriptions only. A score of 1 can occur for different products with identical text features.")

st.caption("Reference: https://amanxai.com/2022/12/19/fashion-recommendation-system-using-python/")
