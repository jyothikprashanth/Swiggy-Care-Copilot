"""Parts B and F: loading versioned models and making real-time / batch predictions.

predict_one(order_dict)                -> real-time: one cleaned order, immediate probability
predict_batch(input_csv, output_csv)   -> batch: a whole file, writes probabilities and flags
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SEGMENTS_CSV = ROOT / "data" / "processed" / "customer_segments.csv"

# Cheapest threshold in the cost table of docs/modelling_report.md (Part B task 6).
RISK_THRESHOLD = 0.2
MODEL_VERSION = "v2"

_cache = {}


def load_model(version="v2"):
    """Load models/model_<version>.pkl (version is "v1" or "v2")."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be 'v1' or 'v2'")
    key = f"model_{version}"
    if key not in _cache:
        _cache[key] = joblib.load(MODELS / f"model_{version}.pkl")
    return _cache[key]


def _feature_columns():
    if "cols" not in _cache:
        _cache["cols"] = joblib.load(MODELS / "feature_columns.pkl")
    return _cache["cols"]


def _segments():
    if "seg" not in _cache:
        _cache["seg"] = pd.read_csv(SEGMENTS_CSV).set_index("customer_id")["segment"]
        _cache["segmenter"] = joblib.load(MODELS / "segmenter.pkl")
    return _cache["seg"], _cache["segmenter"]


def _add_segment(feats):
    """Look the segment up by customer_id; a customer not seen in training is assigned
    with the saved scaler + K-Means from models/segmenter.pkl."""
    seg_map, segmenter = _segments()
    seg = feats["customer_id"].map(seg_map)
    missing = seg.isna()
    if missing.any():
        cols = segmenter["columns"]
        x = segmenter["scaler"].transform(feats.loc[missing, cols])
        seg[missing] = segmenter["kmeans"].predict(x)
    feats = feats.copy()
    feats["segment"] = seg.astype(int)
    return feats


def _matrix(orders):
    from src.train import model_matrix
    feats = _add_segment(build_features(orders))
    return model_matrix(feats).reindex(columns=_feature_columns(), fill_value=0.0)


def predict_one(order_dict, version=MODEL_VERSION):
    """Real-time prediction for ONE cleaned order (all cleaned-order columns except
    refund_requested, including customer_id). Returns probability, threshold and flag."""
    row = pd.DataFrame([{k: v for k, v in order_dict.items() if k != "refund_requested"}])
    proba = float(load_model(version).predict_proba(_matrix(row))[0, 1])
    return {"order_id": order_dict.get("order_id"), "refund_probability": proba,
            "risk_threshold": RISK_THRESHOLD, "flag": proba >= RISK_THRESHOLD, "model_version": version}


def predict_batch(input_csv, output_csv, version=MODEL_VERSION):
    """Batch prediction for a whole CSV of cleaned orders. Writes order_id, probability
    and flag to output_csv and returns the probabilities as a NumPy array."""
    orders = pd.read_csv(input_csv)
    orders = orders.drop(columns=["refund_requested"], errors="ignore")
    proba = load_model(version).predict_proba(_matrix(orders))[:, 1]
    out = pd.DataFrame({"order_id": orders["order_id"], "refund_probability": proba,
                        "flag": proba >= RISK_THRESHOLD})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return np.asarray(proba)
