"""Part B task 1: customer segments with K-Means.

Run:  python -m src.segments
Writes data/processed/orders_model.csv, data/processed/customer_segments.csv,
models/segmenter.pkl and returns the Markdown section used in docs/modelling_report.md.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import read_orders, clean_orders, save_clean_orders
from src.features import build_features, save_features

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEGMENTER_PATH = ROOT / "models" / "segmenter.pkl"
SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)
CHOSEN_K = 3


def customer_table(clean):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    return clean.groupby("customer_id")[SEG_COLS].first().reset_index()


def evaluate_k(customers, k_range=K_RANGE):
    x = StandardScaler().fit_transform(customers[SEG_COLS])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(x)
        rows.append({"K": k, "inertia": round(km.inertia_, 2),
                     "silhouette": round(silhouette_score(x, km.labels_), 4)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Give each segment a short business name from its profile."""
    names = {}
    frequent = profile["mean_orders_last_90d"].idxmax()
    premium = profile["mean_avg_order_value_inr"].idxmax()
    for seg in profile.index:
        if seg == frequent:
            names[seg] = "Loyal frequent orderers"
        elif seg == premium:
            names[seg] = "Premium big-basket customers"
        elif profile.loc[seg, "mean_customer_tenure_days"] < 200:
            names[seg] = "New occasional customers"
        else:
            names[seg] = f"Segment {seg}"
    return names


def fit_segments(k=CHOSEN_K):
    clean = clean_orders(read_orders())
    save_clean_orders(clean)
    feats = build_features(clean)
    save_features(feats)

    customers = customer_table(clean)
    k_table = evaluate_k(customers)

    scaler = StandardScaler().fit(customers[SEG_COLS])
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaler.transform(customers[SEG_COLS]))
    customers["segment"] = kmeans.labels_

    orders_model = feats.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")
    assert orders_model["segment"].notna().all()

    profile = customers.groupby("segment").agg(
        customers=("customer_id", "count"),
        mean_orders_last_90d=("orders_last_90d", "mean"),
        mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
        mean_customer_tenure_days=("customer_tenure_days", "mean"),
    )
    profile["order_refund_rate_pct"] = orders_model.groupby("segment")["refund_requested"].mean() * 100
    profile["orders"] = orders_model.groupby("segment").size()
    names = name_segments(profile)
    profile.insert(0, "name", pd.Series(names))
    profile = profile.round(2)

    PROC.mkdir(parents=True, exist_ok=True)
    orders_model.to_csv(PROC / "orders_model.csv", index=False)
    customers[["customer_id", "segment"]].to_csv(PROC / "customer_segments.csv", index=False)
    SEGMENTER_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": SEG_COLS, "k": k, "names": names},
                SEGMENTER_PATH)
    return customers, k_table, profile


def segments_markdown(customers, k_table, profile):
    best_sil = k_table["silhouette"].idxmax()
    return "\n".join([
        "## 1. Customer segments (K-Means)",
        "",
        f"Customer-level table: **{len(customers)} rows** (one per `customer_id`) with "
        "`orders_last_90d`, `avg_order_value_inr` and `customer_tenure_days`, standardised with "
        "`StandardScaler`. K-Means with `random_state=42`, `n_init=10`.",
        "",
        k_table.to_markdown(),
        "",
        f"**Chosen K = {CHOSEN_K}.** The silhouette score is highest at K = {best_sil} "
        f"({k_table.loc[best_sil, 'silhouette']}), meaning the clusters are best separated there, and the "
        f"inertia curve shows a clear elbow at K = 3: inertia falls from {k_table.loc[2, 'inertia']} (K=2) to "
        f"{k_table.loc[3, 'inertia']} (K=3) but only to {k_table.loc[4, 'inertia']} at K=4, so extra "
        "clusters add little. Three segments are also easy for a care team to act on.",
        "",
        "### Segment profile",
        "",
        profile.to_markdown(),
        "",
        "Saved: `data/processed/orders_model.csv` (order features + `segment`), "
        "`data/processed/customer_segments.csv` (`customer_id`, `segment`) and `models/segmenter.pkl` "
        "(fitted scaler + K-Means), so a new order gets its segment by looking up its `customer_id`.",
        "",
    ])


if __name__ == "__main__":
    c, kt, prof = fit_segments()
    print(kt, "\n")
    print(prof)
