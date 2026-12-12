"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start from the repository root:
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
Then open http://127.0.0.1:8000/docs
"""
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_VERSION, RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0",
              description="Refund-risk scoring, ticket triage and a policy-grounded care agent. Synthetic data only.")
SESSIONS: dict = {}  # one Memory per session_id


class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (everything except refund_requested)."""
    order_id: str = Field(..., pattern=r"^ORD\d{6}$", examples=["ORD000266"])
    customer_id: str = Field(..., pattern=r"^C\d{4}$", examples=["C0861"])
    order_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$|^\d{2}-\d{2}-\d{4}$", examples=["2026-05-08"])
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0, le=15)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1, le=5)
    customer_age: float = Field(..., ge=10, le=110)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: Optional[bool] = None


class TriageIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty or whitespace only")
        return v


class AskIn(BaseModel):
    message: str = Field(..., max_length=2000)
    session_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    try:
        res = predict_one(order.model_dump(exclude_none=True))
    except Exception as exc:  # never crash: unexpected input becomes a 400
        raise HTTPException(status_code=400, detail=f"could not score this order: {exc}")
    return {"order_id": order.order_id, "customer_id": order.customer_id,
            "refund_probability": round(res["refund_probability"], 4),
            "risk_threshold": RISK_THRESHOLD, "flag": bool(res["flag"]), "model_version": res["model_version"]}


@app.post("/triage")
def triage(req: TriageIn):
    category, confidence = classify_ticket(req.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    memory = SESSIONS.setdefault(req.session_id, Memory())
    result = run_agent(req.message, memory)
    return {"session_id": req.session_id, "answer": result["answer"], "trace": result["trace"],
            "tools_called": result["tools_called"], "turn": result["turn"]}
