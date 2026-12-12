"""Part A: exploratory findings. Run:  python -m src.eda  -> writes docs/eda_findings.md

Statistics are computed on the 4,000 unique orders (exact duplicates removed). For (a) and (b)
missing ratings are left out (not filled), so the fill value does not distort the distribution.
"""
from pathlib import Path

import pandas as pd

from src.data import read_orders, iqr_fences

ROOT = Path(__file__).resolve().parents[1]
EDA_COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number_summary(df, cols=EDA_COLS):
    rows = {}
    for c in cols:
        s = df[c].dropna()
        rows[c] = {"min": s.min(), "Q1": s.quantile(0.25), "median": s.median(),
                   "Q3": s.quantile(0.75), "max": s.max(), "skewness": round(s.skew(), 3)}
    return pd.DataFrame(rows).T


def outlier_counts(df, cols=EDA_COLS):
    rows = {}
    for c in cols:
        s = df[c].dropna()
        q1, q3, low, high = iqr_fences(s)
        rows[c] = {"lower_fence": round(low, 2), "upper_fence": round(high, 2),
                   "below_lower": int((s < low).sum()), "above_upper": int((s > high).sum()),
                   "total_outliers": int(((s < low) | (s > high)).sum())}
    return pd.DataFrame(rows).T


def refund_correlations(df):
    num = df.select_dtypes("number")
    corr = num.corr()["refund_requested"].drop("refund_requested")
    return corr.reindex(corr.abs().sort_values(ascending=False).index).round(4).to_frame("corr_with_refund")


def refund_rate_by(df, col):
    g = df.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", refund_rate_pct="mean")
    g["refund_rate_pct"] = (g["refund_rate_pct"] * 100).round(2)
    return g


def write_eda_report(path=ROOT / "docs" / "eda_findings.md"):
    df = read_orders().drop_duplicates(keep="first").reset_index(drop=True)
    summary = five_number_summary(df)
    most_skewed = summary["skewness"].abs().idxmax()
    outliers = outlier_counts(df)
    corr = refund_correlations(df)
    tier, pay, wea = (refund_rate_by(df, c) for c in ["city_tier", "payment_mode", "weather"])
    top = corr.index[0]

    lines = [
        "# EDA findings (Part A)",
        "",
        "Computed by `python -m src.eda` on the 4,000 unique orders (80 exact duplicates removed). "
        "Missing `restaurant_rating` values (165) are excluded from (a) and (b) rather than filled.",
        "",
        "## (a) Five-number summary",
        "",
        summary.round(2).to_markdown(),
        "",
        f"**Most skewed column: `{most_skewed}`** (skewness {summary.loc[most_skewed, 'skewness']}). "
        "Its median is close to Q1 and Q3, but a long right tail of large values (the 8 injected orders of "
        "4,500 to 9,000 INR plus the big orders of high-spending customers) pulls the maximum far above the "
        "rest, so the distribution is strongly right-skewed.",
        "",
        "## (b) Outliers by the 1.5 x IQR rule",
        "",
        "Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.",
        "",
        outliers.to_markdown(),
        "",
        "## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)",
        "",
        corr.to_markdown(),
        "",
        f"The strongest relationship is with `{top}` ({corr.iloc[0, 0]}): later deliveries go with more "
        "refund requests. The remaining correlations are weak, as expected for a binary target with a "
        "10.7 percent positive rate.",
        "",
        "## (d) Refund rate by group (percent of orders with `refund_requested = 1`)",
        "",
        "### By `city_tier`",
        "",
        tier.to_markdown(),
        "",
        "### By `payment_mode`",
        "",
        pay.to_markdown(),
        "",
        "### By `weather`",
        "",
        wea.to_markdown(),
        "",
        f"Tier-2 cities ({tier.loc['Tier-2', 'refund_rate_pct']} percent) and rainy orders "
        f"({wea.loc['Rain', 'refund_rate_pct']} percent) have higher refund rates than Metro "
        f"({tier.loc['Metro', 'refund_rate_pct']} percent) and clear weather "
        f"({wea.loc['Clear', 'refund_rate_pct']} percent), which matches their longer delivery delays. "
        f"Among payment modes, `{pay['refund_rate_pct'].idxmax()}` has the highest rate "
        f"({pay['refund_rate_pct'].max()} percent) and `{pay['refund_rate_pct'].idxmin()}` the lowest "
        f"({pay['refund_rate_pct'].min()} percent); the spread between payment modes is small "
        "compared with the tier and weather gaps.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return summary, outliers, corr, tier, pay, wea


if __name__ == "__main__":
    for part in write_eda_report():
        print(part, "\n")
