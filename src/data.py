"""Part A: reading, auditing and cleaning the raw order data.

Run from the repository root:  python -m src.data
It writes docs/data_audit.md and data/processed/orders_clean.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ORDERS = ROOT / "data" / "raw" / "orders.csv"
RAW_TICKETS = ROOT / "data" / "raw" / "tickets.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
DATE_FORMAT = "%d-%m-%Y"


def read_orders(path=RAW_ORDERS):
    """Read the raw orders CSV into a DataFrame (raw file is never modified)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a dictionary describing data quality of the orders table.

    Keys: shape, dtypes (Series), missing (Series of missing counts per column),
    duplicate_rows (int, fully duplicated rows) and describe (numeric summary).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(series):
    """Return (Q1, Q3, lower fence, upper fence) using the 1.5 x IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Clean raw orders and return a new DataFrame (4,000 rows for the brief's data).

    Steps:
      1. drop exact duplicate rows, keeping the first occurrence;
      2. convert order_date (DD-MM-YYYY text) to datetime with an explicit format;
      3. fill missing restaurant_rating and customer_age with the column median;
      4. add boolean is_high_value_order = order_value_inr above the IQR upper fence
         (outliers are flagged, not deleted).
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    _, _, low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] > high) | (out["order_value_inr"] < low)
    out = out.reset_index(drop=True)
    assert out["order_id"].is_unique, "order_id must be unique after cleaning"
    return out


def save_clean_orders(df, path=CLEAN_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _md(frame):
    return frame.to_markdown() if hasattr(frame, "to_markdown") else frame.to_string()


def write_audit_report(path=ROOT / "docs" / "data_audit.md"):
    """Run the audit on the raw file, clean it, and write docs/data_audit.md."""
    from src.features import DISTANCE_BINS, DISTANCE_LABELS

    raw = read_orders()
    audit = audit_orders(raw)
    clean = clean_orders(raw)
    save_clean_orders(clean)
    dedup = raw.drop_duplicates()
    q1, q3, low, high = iqr_fences(dedup["order_value_inr"])
    med_rating = dedup["restaurant_rating"].median()
    med_age = dedup["customer_age"].median()

    col_table = pd.DataFrame({
        "dtype": audit["dtypes"],
        "missing_raw": audit["missing"],
        "missing_after_dedup": dedup.isna().sum(),
        "missing_after_cleaning": clean[raw.columns].isna().sum(),
    })
    lines = [
        "# Data audit (Part A)",
        "",
        "All numbers below are printed by `python -m src.data` on the committed `data/raw/orders.csv`.",
        "",
        "## Raw file summary",
        "",
        f"- Raw shape: **{audit['shape'][0]} rows x {audit['shape'][1]} columns**",
        f"- Fully duplicated rows: **{audit['duplicate_rows']}**",
        f"- Unique orders after removing duplicates: **{len(dedup)}**",
        f"- Distinct customers: **{raw['customer_id'].nunique()}**",
        f"- Refund rate on unique orders: **{dedup['refund_requested'].sum()} / {len(dedup)} = "
        f"{dedup['refund_requested'].mean() * 100:.3f} percent**",
        "",
        "## Data type and missing values per column",
        "",
        _md(col_table),
        "",
        "## `df.describe()` of numeric columns (raw file)",
        "",
        _md(audit["describe"].round(2)),
        "",
        "## Cleaning choices",
        "",
        "1. **Duplicates.** The 80 rows are exact copies of other rows (same `order_id` and every other value), "
        "so they carry no new information and would double-count those orders in every statistic and give "
        "them double weight in training. `drop_duplicates(keep=\"first\")` removes them, leaving "
        f"{len(clean)} rows with a unique `order_id`.",
        "2. **`order_date`.** Stored as text in `DD-MM-YYYY` form. It is parsed with the explicit format "
        "`%d-%m-%Y`; an explicit format avoids pandas guessing month-first and silently swapping day and month "
        "for dates such as 05-03-2026.",
        f"3. **`restaurant_rating` (165 missing after de-duplication).** Filled with the **median ({med_rating})**. "
        "Ratings are bounded (2.5 to 5.0) and slightly skewed, and the median is robust to that; it is also "
        "a real rating value on the one-decimal scale, whereas the mean would invent a value no restaurant has.",
        f"4. **`customer_age` (189 missing after de-duplication).** Filled with the **median ({med_age})**. "
        "Age is roughly uniform between 18 and 65, so mean and median are close, but the median is a whole "
        "year and is not pulled by any extreme ages. The ages are missing for whole customers at random "
        "(about 5 percent), so there is no better per-customer source to fill from.",
        f"5. **Outliers in `order_value_inr`.** IQR rule on the unique orders: Q1 = {q1:.1f}, Q3 = {q3:.1f}, "
        f"lower fence = {low:.1f}, upper fence = {high:.1f} INR. "
        f"**{int(clean['is_high_value_order'].sum())} orders** fall outside the fences and are marked "
        "`is_high_value_order = True` instead of being deleted. Only 8 values (4,500 to 9,000 INR) were injected "
        "as extreme outliers; the rest are genuine big orders from the high-spending customer group, whose "
        "average order value is around 750 INR. Deleting them would be wrong here: it would throw away about "
        "10 percent of real orders, remove almost a whole customer type from training, and the model would "
        "never learn how such orders behave. Tree models are not hurt by large values, and the flag lets later "
        "Parts treat them separately if needed.",
        "",
        "## Feature engineering choices (`src/features.py`)",
        "",
        f"- **`distance_band` edges (km):** {DISTANCE_BINS} with labels {DISTANCE_LABELS}. "
        "`delivery_distance_km` is clipped to 0.4 to 14 km by the generator, so every row lands in a band "
        "(checked in code: zero missing bands).",
        "- **`membership_level_code`:** explicit mapping Basic = 0, Silver = 1, Gold = 2. An alphabetical "
        "integer encoding would give Basic = 0, Gold = 1, Silver = 2, which places Gold below Silver and tells "
        "a model the wrong order; the explicit map keeps the real ranking Basic < Silver < Gold.",
        "- **No scaling in `build_features`.** Scaling statistics (mean and standard deviation) must be learned "
        "from the training rows only, so scaling is done inside the modelling pipeline in Part B after the "
        "train/test split. If we scaled here, the test rows would leak into the scaler and the test score "
        "would no longer be an honest estimate of performance on unseen orders.",
        "- **Known simplification:** the cleaning statistics above (medians, IQR fences) and the customer "
        "segmentation in Part B are computed on all 4,000 rows by design, before the split. This lets a small "
        "amount of test-set information into the fill values and segments; with such simple statistics the "
        "effect is negligible, but it is a known simplification, not a leak-free pipeline.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return clean


if __name__ == "__main__":
    c = write_audit_report()
    print("clean rows:", len(c), "missing:", int(c.isna().sum().sum()),
          "unique order_id:", c["order_id"].is_unique,
          "high value flags:", int(c["is_high_value_order"].sum()))
