"""Part A: feature engineering on cleaned orders.

Run from the repository root:  python -m src.features
It writes data/processed/orders_features.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "orders_features.csv"

DISTANCE_BINS = [0, 2, 4, 6, 9, 15]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9km+"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]
NUMERIC_KEEP = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
                "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
                "customer_tenure_days", "orders_last_90d", "avg_order_value_inr"]

# Fixed category levels so a single new order gets exactly the same columns as training.
CATEGORY_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def _to_datetime(col):
    """Accept a datetime column, ISO text (YYYY-MM-DD, as saved in orders_clean.csv)
    or raw DD-MM-YYYY text, always with an explicit format."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    text = col.astype(str).str.slice(0, 10)
    if text.str.match(r"^\d{4}-\d{2}-\d{2}$").all():
        return pd.to_datetime(text, format="%Y-%m-%d")
    return pd.to_datetime(text, format="%d-%m-%Y")


def build_features(df):
    """Take cleaned orders and return a NEW feature DataFrame (no scaling).

    Adds date-time features, delay_min, delay_ratio, value_per_item, distance_band,
    membership_level_code and one-hot columns, and keeps customer_id, order_id and
    refund_requested (if present) for joins and the target.
    """
    data = df.copy()
    data["order_date"] = _to_datetime(data["order_date"])

    out = pd.DataFrame({"order_id": data["order_id"], "customer_id": data["customer_id"]})
    for col in NUMERIC_KEEP:
        out[col] = data[col]
    if "is_high_value_order" in data:
        out["is_high_value_order"] = data["is_high_value_order"].astype(bool)

    # date-time features
    out["order_month"] = data["order_date"].dt.month
    out["order_dayofweek"] = data["order_date"].dt.dayofweek  # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # derived features
    out["delay_min"] = data["actual_delivery_min"] - data["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / data["promised_eta_min"]
    out["value_per_item"] = data["order_value_inr"] / data["items_count"]

    # binned feature (manual edges; every row must land in a band)
    out["distance_band"] = pd.cut(data["delivery_distance_km"], bins=DISTANCE_BINS,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)

    # ordinal encoding
    out["membership_level_code"] = data["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    # one-hot encoding with fixed levels
    for col in ONE_HOT_COLS:
        cat = pd.Categorical(data[col], categories=CATEGORY_LEVELS[col])
        dummies = pd.get_dummies(cat, prefix=col, dtype=int)
        dummies.index = data.index
        out = pd.concat([out, dummies], axis=1)

    if "refund_requested" in data:
        out["refund_requested"] = data["refund_requested"].astype(int)
    return out


def save_features(df, path=FEATURES_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    from src.data import read_orders, clean_orders

    feats = build_features(clean_orders(read_orders()))
    save_features(feats)
    print("features shape:", feats.shape)
    print("distance_band missing:", int((feats["distance_band"] == "nan").sum()))
    print(feats["distance_band"].value_counts().sort_index().to_dict())
    print("membership order check:", feats.groupby("membership_level_code")["orders_last_90d"].mean().round(1).to_dict())
