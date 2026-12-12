"""Part E: the four agent tools. Each is a plain function that returns a dictionary and never raises
for bad input: a malformed or unknown order ID gives {"error": ...}."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_orders = {}


def _orders_table():
    if "df" not in _orders:
        _orders["df"] = pd.read_csv(CLEAN_PATH).set_index("order_id", drop=False)
    return _orders["df"]


def _find(order_id):
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, {"error": f"Malformed order ID {order_id!r}: it must be ORD followed by exactly six digits."}
    df = _orders_table()
    if order_id not in df.index:
        return None, {"error": f"Order {order_id} was not found."}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level, or {"error": ...} if the ID is malformed or not found."""
    row, err = _find(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay of 60 minutes or more -> INR 100; 30 minutes or more -> INR 50;
    otherwise INR 0. Returns order_id, delay_min, compensation_inr and policy_id (or {"error": ...})."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01",
            "promised_eta_min": details["promised_eta_min"], "actual_delivery_min": details["actual_delivery_min"]}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl and
    return the refund probability and whether it is at or above RISK_THRESHOLD (or {"error": ...})."""
    row, err = _find(order_id)
    if err:
        return err
    from src.predict import RISK_THRESHOLD, predict_one
    res = predict_one(row.to_dict(), version="v2")
    return {"order_id": order_id, "refund_probability": round(res["refund_probability"], 4),
            "risk_threshold": RISK_THRESHOLD, "at_or_above_threshold": bool(res["flag"])}


def search_policy(query):
    """Call the Part D retrieval and return the top-3 policy chunks with scores."""
    from src.rag import retrieve
    results = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": r["policy_id"], "score": r["score"], "text": r["text"]}
                                        for r in results]}
