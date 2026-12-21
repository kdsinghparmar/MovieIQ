from pathlib import Path
import pandas as pd
import streamlit as st

from pipeline import run_pipeline

st.set_page_config(page_title="MovieIQ", layout="wide")
st.title("MovieIQ — Predictive Analytics on Film Success")


@st.cache_resource
def load_assets():
    return run_pipeline("movies.csv", "assets")


df, model, metrics = load_assets()

# Sidebar filters
all_genres = sorted({g for lst in df["genre_list"] for g in lst})
selected_genres = st.sidebar.multiselect("Genres", all_genres, default=all_genres)
min_vote = st.sidebar.slider("Minimum Vote Average", 0.0, 10.0, 3.0, 0.1)

filtered = df[df["vote_average"] >= min_vote]
if selected_genres:
    filtered = filtered[filtered["genre_list"].apply(lambda lst: any(g in selected_genres for g in lst))]

c1, c2, c3 = st.columns(3)
c1.metric("Filtered Movies", len(filtered))
c2.metric("Success Rate", f"{filtered['success'].mean():.1%}" if len(filtered) else "N/A")
c3.metric("Model Accuracy", f"{metrics['accuracy']:.1%}")

# Saved EDA & evaluation charts
assets = Path("assets")
st.subheader("EDA & Model Visuals")
col_a, col_b = st.columns(2)
for idx, name in enumerate(["budget_vs_revenue.png", "genre_success.png", "corr_heatmap.png", "confusion_matrix.png"]):
    img_path = assets / name
    if img_path.exists():
        target_col = col_a if idx % 2 == 0 else col_b
        target_col.image(str(img_path), caption=name, width="stretch")

# Statistical test & model summary
st.subheader("Statistical Tests & Model Metrics")
st.json(metrics)

# Live movie prediction form
st.subheader("Predict New Movie Success")
budget = st.number_input("Budget ($)", min_value=100_000.0, value=100_000_000.0, step=1_000_000.0)
popularity = st.number_input("Popularity", min_value=0.0, value=50.0)
runtime = st.number_input("Runtime (minutes)", min_value=30.0, value=130.0)
vote_average = st.number_input("Vote Average", min_value=0.0, max_value=10.0, value=6.0)

if st.button("Predict"):
    X_new = pd.DataFrame(
        [[budget, popularity, runtime, vote_average]],
        columns=["budget", "popularity", "runtime", "vote_average"],
    )
    prob = float(model.predict_proba(X_new)[0][1])
    label = "Success" if prob >= 0.5 else "Not Successful"
    st.success(f"Prediction: {label} (Success probability: {prob:.1%})")