import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split


def parse_genres(val):
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [
                    item["name"].strip() if isinstance(item, dict) and "name" in item else str(item).strip()
                    for item in parsed
                ]
        except (ValueError, SyntaxError):
            pass
    return [g.strip() for g in text.split("|") if g.strip()]


def run_pipeline(csv_path="movies.csv", assets_dir="assets"):
    assets = Path(assets_dir)
    assets.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path)
    num_cols = ["budget", "revenue", "popularity", "runtime", "vote_average"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["budget", "revenue", "vote_average"]).copy()
    df["runtime"] = df["runtime"].fillna(df["runtime"].median())
    df["popularity"] = df["popularity"].fillna(df["popularity"].median())

    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    df["genre_list"] = df["genres"].apply(parse_genres)
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")

    # Chart 1: Budget vs Revenue
    plt.figure(figsize=(7, 4.5))
    sns.scatterplot(data=df, x="budget", y="revenue", hue="success", alpha=0.5)
    plt.title("Budget vs Revenue")
    plt.tight_layout()
    plt.savefig(assets / "budget_vs_revenue.png")
    plt.close()

    # Chart 2: Genre Success Rate
    exploded = df.explode("genre_list").dropna(subset=["genre_list"])
    genre_rate = exploded.groupby("genre_list")["success"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 4.5))
    sns.barplot(x=genre_rate.values, y=genre_rate.index)
    plt.xlabel("Success Rate")
    plt.title("Success Rate by Genre")
    plt.tight_layout()
    plt.savefig(assets / "genre_success.png")
    plt.close()

    # Chart 3: Correlation Heatmap
    plt.figure(figsize=(7, 5))
    sns.heatmap(df[num_cols + ["success"]].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(assets / "corr_heatmap.png")
    plt.close()

    # Stage 3: Statistical Tests
    t_stat, t_pval = stats.ttest_ind(
        df.loc[df["success"] == 1, "popularity"],
        df.loc[df["success"] == 0, "popularity"],
        equal_var=False,
        nan_policy="omit",
    )
    ct = pd.crosstab(df["primary_genre"], df["success"])
    chi2_stat, chi2_pval, _, _ = stats.chi2_contingency(ct)

    # Stage 4: Random Forest (revenue & title excluded to avoid leakage/noise)
    feature_cols = ["budget", "popularity", "runtime", "vote_average"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[feature_cols], df["success"], test_size=0.2, random_state=42, stratify=df["success"]
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)

    # Chart 4: Confusion Matrix
    cm = confusion_matrix(y_te, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(assets / "confusion_matrix.png")
    plt.close()

    metrics = {
        "rows": int(len(df)),
        "success_rate": round(float(df["success"].mean()), 4),
        "t_test": {"t": round(float(t_stat), 4), "p": round(float(t_pval), 4)},
        "chi2": {"chi2": round(float(chi2_stat), 4), "p": round(float(chi2_pval), 4)},
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "precision": round(float(precision_score(y_te, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, preds, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "feature_importance": dict(zip(feature_cols, model.feature_importances_.round(4))),
    }
    (assets / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return df, model, metrics


if __name__ == "__main__":
    _, _, m = run_pipeline()
    print("Done! Metrics:", m)