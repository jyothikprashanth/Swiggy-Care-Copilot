"""Acceptance checks from the brief. Run from the repository root:  python -m pytest -q"""
import re

import numpy as np
import pandas as pd
import pytest

from src.data import clean_orders, read_orders, read_tickets
from src.features import build_features


@pytest.fixture(scope="module")
def clean():
    return clean_orders(read_orders())


# ---------------- Part A
def test_raw_file_matches_reference():
    raw = read_orders()
    assert raw.shape == (4080, 21) and raw.duplicated().sum() == 80
    assert raw["restaurant_rating"].isna().sum() == 169 and raw["customer_age"].isna().sum() == 195


def test_clean_orders(clean):
    assert len(clean) == 4000 and clean.isna().sum().sum() == 0 and clean["order_id"].is_unique
    assert clean["refund_requested"].sum() == 427


def test_build_features(clean):
    f = build_features(clean)
    for col in ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
                "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested"]:
        assert col in f.columns
    assert (f["distance_band"] != "nan").all()
    assert any(c.startswith("payment_mode_") for c in f.columns)
    order = clean.assign(code=f["membership_level_code"]).groupby("membership_level")["code"].first()
    assert order["Basic"] < order["Silver"] < order["Gold"]


# ---------------- Part B
def test_models_and_threshold():
    from src.predict import RISK_THRESHOLD, load_model
    assert load_model("v1") is not None and load_model("v2") is not None
    report = open("docs/modelling_report.md", encoding="utf-8").read()
    assert f"Cheapest threshold: {RISK_THRESHOLD}" in report


def test_predict_one_matches_batch(tmp_path):
    from src.predict import predict_batch, predict_one
    proba = predict_batch("data/processed/orders_clean.csv", tmp_path / "p.csv")
    df = pd.read_csv("data/processed/orders_clean.csv").head(20)
    one = np.array([predict_one(r.to_dict())["refund_probability"] for _, r in df.iterrows()])
    assert np.max(np.abs(one - proba[:20])) <= 1e-9


# ---------------- Part C
def test_clean_text_all_tickets():
    from src.text import clean_text
    for t in read_tickets()["ticket_text"]:
        s = " ".join(clean_text(t))
        assert not re.search(r"https?://|www\.|@|#|ord\d|[^a-z ]", s), s


def test_tfidf_manual():
    import math
    from src.text import tfidf_manual
    corpus = [["refund", "late", "refund"], ["late"], ["app"]]
    assert abs(tfidf_manual(corpus, 0, "refund") - (2 / 3) * math.log(3 / 1)) < 1e-12


def test_classify_ticket_late():
    from src.text import classify_ticket
    assert classify_ticket("my order has not arrived and it is late")[0] == "late_delivery"


# ---------------- Part D
def test_chunkers_and_cosine():
    from sklearn.metrics.pairwise import cosine_similarity
    from src.rag import cosine_sim, fixed_chunks, section_chunks
    secs = section_chunks()
    assert [c["policy_id"] for c in secs] == [f"P{i:02d}" for i in range(1, 13)]
    assert len(fixed_chunks()) > 0
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=384), rng.normal(size=384)
        assert abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) < 1e-6


def test_retrieve_sorted_and_refusals():
    from src.llm import NO_POLICY, answer, build_prompt, mock_llm
    from src.rag import retrieve
    res = retrieve("Can I use two coupons together?")
    assert [r["score"] for r in res] == sorted([r["score"] for r in res], reverse=True)
    for q in ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
              "How do I invest in mutual funds?"]:
        assert answer(q)["answer"] == NO_POLICY
    p = build_prompt("Can I use two coupons together?", res)
    for section in ["## Goal", "## Context", "## Constraint", "## Format", "## Example"]:
        assert section in p
    assert mock_llm(p) == mock_llm(p) and mock_llm(p).endswith("[P08]")


# ---------------- Part E
def test_tools_errors():
    from src.tools import check_delay_compensation, get_order_details
    assert "error" in get_order_details("ORD00026") and "error" in get_order_details("ORD999999")
    assert check_delay_compensation("ORD000009")["compensation_inr"] == 50   # delay 30
    assert check_delay_compensation("ORD000001")["compensation_inr"] == 0    # delay 29
    assert check_delay_compensation("ORD000266")["compensation_inr"] == 100  # delay 104


def test_agent_validation():
    from src.agent import run_agent
    from src.memory import Memory
    assert run_agent("Where is ORD00026?", Memory())["tools_called"] == []
    assert run_agent("   ", Memory())["tools_called"] == []
    assert run_agent("ORD999999 never reached me", Memory())["tools_called"] == ["get_order_details"]
    r = run_agent("How long does a card refund take?", Memory())
    assert "search_policy" in r["tools_called"] and r["answer"].endswith("[P02]")
    for e in r["trace"]:
        assert set(e) == {"thought", "action", "action_input", "observation"}


# ---------------- Part F
def test_api_rejects_invalid():
    from fastapi.testclient import TestClient
    from app import app
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.post("/triage", json={"text": "  "}).status_code == 422
    assert c.post("/ask", json={"message": "hi"}).status_code == 422
    assert c.post("/predict-risk", json={"order_id": "bad"}).status_code == 422
