"""Pydantic request and response schemas for FastAPI endpoints (PRD Section 12.1)."""
from pydantic import BaseModel, Field


class CustomerFeaturesInput(BaseModel):
    """Input payload for single-customer churn, CLV, and segment scoring."""

    customer_id: int = Field(..., ge=1, description="Unique numeric customer identifier")
    recency_days: float = Field(..., ge=0.0, description="Days since last purchase")
    frequency: int = Field(..., ge=1, description="Distinct positive orders")
    monetary_total: float = Field(..., description="Total net spend")
    historical_clv: float = Field(..., description="Cumulative historical spend")
    monetary_avg: float = Field(..., ge=0.0, description="Average order value")
    avg_basket_size: float = Field(..., ge=0.0, description="Average units per order")
    purchase_frequency_trend: float = Field(0.0, description="Monthly order count slope")
    inter_purchase_std_days: float = Field(0.0, ge=0.0, description="Std dev of days between orders")
    seasonal_concentration: float = Field(0.0, ge=0.0, le=1.0, description="Q4 spend share")
    cat_affinity_851: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_224: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_212: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_221: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_207: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_848: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_223: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_219: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_227: float = Field(0.0, ge=0.0, le=1.0)
    cat_affinity_229: float = Field(0.0, ge=0.0, le=1.0)
    return_rate: float = Field(0.0, ge=0.0, le=1.0, description="Returned units / gross units")
    discount_sensitivity: float = Field(0.0, ge=0.0, le=1.0, description="Discounted invoice share")
    engagement_score: float = Field(..., ge=0.0, le=100.0, description="Composite 0-100 score")
    Country: str = Field("United Kingdom", min_length=2, description="Primary customer country")


class ShapDriverOut(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    """Unified prediction response for API and dashboard consumption."""

    customer_id: int
    churn_probability: float
    churn_predicted: int
    risk_tier: str
    predicted_clv_90d: float
    segment_id: int
    segment_label: str
    anomaly_score: float
    is_anomaly: int
    plain_language_explanation: str
    top_drivers: list[ShapDriverOut]