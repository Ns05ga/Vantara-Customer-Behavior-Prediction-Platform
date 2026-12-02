"""FastAPI REST service for Vantara Customer Behavior Prediction Platform (PRD Section 12.1)."""
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from api.database import CustomerPredictionRecord, SessionLocal, get_db, init_db
from api.schemas.prediction import CustomerFeaturesInput, PredictionResponse
from src.explainability.explainer import ChurnExplainer
from src.models.preprocess import get_feature_columns
from src.models.train_dl import SpendingAutoencoder
from src.segmentation.cluster import CLUSTER_FEATURES
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_STATE: dict[str, Any] = {}


def _load_artifacts() -> None:
    """Load serialized churn, CLV, segmentation, autoencoder, and SHAP artifacts into memory."""
    cfg = load_config()
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", cfg["paths"]["artifacts_dir"]))

    explainer = ChurnExplainer(artifacts_dir)
    clv_bundle = joblib.load(artifacts_dir / "best_clv_model.joblib")
    prep_unscaled = joblib.load(artifacts_dir / "preprocessor_unscaled.joblib")
    seg_bundle = joblib.load(artifacts_dir / "segmentation_pipeline.joblib")

    ae_ckpt = torch.load(artifacts_dir / "spending_autoencoder.pt", map_location="cpu", weights_only=True)
    ae_model = SpendingAutoencoder(input_dim=len(ae_ckpt["features"]))
    ae_model.load_state_dict(ae_ckpt["state_dict"])
    ae_model.eval()
    ae_scaler = joblib.load(artifacts_dir / "autoencoder_scaler.joblib")

    MODEL_STATE.update({
        "explainer": explainer,
        "clv_model": clv_bundle["model"],
        "clv_model_name": clv_bundle["model_name"],
        "prep_unscaled": prep_unscaled,
        "seg": seg_bundle,
        "ae_model": ae_model,
        "ae_scaler": ae_scaler,
        "ae_threshold": float(ae_ckpt["threshold"]),
        "ae_features": ae_ckpt["features"],
        "artifacts_dir": str(artifacts_dir),
    })
    logger.info("Loaded all production ML/DL/XAI artifacts from %s", artifacts_dir)


def score_dataframe(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Score a DataFrame of customer feature rows across churn, CLV, segmentation, and anomaly models."""
    exp: ChurnExplainer = MODEL_STATE["explainer"]
    prep_unscaled = MODEL_STATE["prep_unscaled"]
    clv_model = MODEL_STATE["clv_model"]
    seg = MODEL_STATE["seg"]
    ae_model: SpendingAutoencoder = MODEL_STATE["ae_model"]
    ae_scaler = MODEL_STATE["ae_scaler"]
    ae_thresh: float = MODEL_STATE["ae_threshold"]
    ae_cols: list[str] = MODEL_STATE["ae_features"]

    # Ensure all expected feature columns exist (fill missing cat_affinity_* with 0.0)
    expected_num, _ = get_feature_columns(pd.read_parquet(load_config()["paths"]["processed_features"]))
    for col in expected_num:
        if col not in df.columns:
            df[col] = 0.0
    if "Country" not in df.columns:
        df["Country"] = "United Kingdom"

    # 1. CLV prediction
    X_unscaled = prep_unscaled.transform(df[expected_num + ["Country"]])
    clv_preds = np.expm1(np.clip(clv_model.predict(X_unscaled), a_min=0.0, a_max=None))

    # 2. Segmentation assignment
    X_seg = df[CLUSTER_FEATURES].copy()
    for c in ["frequency", "monetary_total", "avg_basket_size"]:
        X_seg[c] = np.log1p(X_seg[c].clip(lower=0.0))
    seg_ids = seg["kmeans"].predict(seg["scaler"].transform(X_seg))

    # 3. Autoencoder anomaly detection
    X_ae = ae_scaler.transform(df[ae_cols].fillna(0.0).values)
    with torch.no_grad():
        t_in = torch.tensor(X_ae, dtype=torch.float32)
        ae_err = ((ae_model(t_in) - t_in) ** 2).mean(dim=1).numpy()

    # 4. Churn + SHAP explanation per customer
    results = []
    for i in range(len(df)):
        row_df = df.iloc[[i]]
        exp_out = exp.explain_row(row_df)
        cid = int(df.iloc[i]["Customer ID"])
        sid = int(seg_ids[i])
        results.append({
            "customer_id": cid,
            "country": str(df.iloc[i]["Country"]),
            "recency_days": float(df.iloc[i]["recency_days"]),
            "frequency": int(df.iloc[i]["frequency"]),
            "monetary_total": float(df.iloc[i]["monetary_total"]),
            "engagement_score": float(df.iloc[i]["engagement_score"]),
            "churn_probability": exp_out["churn_probability"],
            "churn_predicted": exp_out["churn_predicted"],
            "risk_tier": exp_out["risk_tier"],
            "predicted_clv_90d": round(float(clv_preds[i]), 2),
            "segment_id": sid,
            "segment_label": seg["profile_map"].get(sid, f"Cluster {sid}"),
            "anomaly_score": round(float(ae_err[i]), 4),
            "is_anomaly": int(ae_err[i] > ae_thresh),
            "plain_language_explanation": exp_out["plain_language_explanation"],
            "top_drivers": exp_out["top_drivers"],
        })
    return results


def _upsert_predictions(db: Session, scored_rows: list[dict[str, Any]]) -> None:
    """Persist scored predictions into database."""
    for item in scored_rows:
        db_obj = CustomerPredictionRecord(
            customer_id=item["customer_id"],
            country=item["country"],
            recency_days=item["recency_days"],
            frequency=item["frequency"],
            monetary_total=item["monetary_total"],
            engagement_score=item["engagement_score"],
            churn_probability=item["churn_probability"],
            churn_predicted=item["churn_predicted"],
            risk_tier=item["risk_tier"],
            predicted_clv_90d=item["predicted_clv_90d"],
            segment_id=item["segment_id"],
            segment_label=item["segment_label"],
            anomaly_score=item["anomaly_score"],
            is_anomaly=item["is_anomaly"],
            plain_language_explanation=item["plain_language_explanation"],
        )
        db.merge(db_obj)
    db.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB, load models, and seed initial batch predictions if DB is empty."""
    init_db()
    _load_artifacts()
    db = SessionLocal()
    try:
        if db.query(CustomerPredictionRecord).count() == 0:
            feat_path = Path(load_config()["paths"]["processed_features"])
            if feat_path.exists():
                logger.info("Seeding database with initial scored customer predictions...")
                df_all = pd.read_parquet(feat_path)
                scored = score_dataframe(df_all)
                _upsert_predictions(db, scored)
                logger.info("Seeded %d customer predictions into database.", len(scored))
    finally:
        db.close()
    yield


app = FastAPI(
    title="Vantara Customer Behavior Prediction API",
    version="1.0.0",
    description="REST API for churn risk scoring, 90-day CLV prediction, segmentation, and SHAP explainability.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Health-check endpoint verifying model artifacts and DB connectivity."""
    count = db.query(CustomerPredictionRecord).count()
    return {
        "status": "healthy",
        "churn_model": MODEL_STATE["explainer"].model_name,
        "clv_model": MODEL_STATE["clv_model_name"],
        "persisted_customers": count,
    }


@app.get("/metadata")
def model_metadata() -> dict[str, Any]:
    """Return active production model metadata and evaluation summaries."""
    artifacts_dir = Path(MODEL_STATE["artifacts_dir"])
    comp_path = artifacts_dir / "all_models_consolidated.csv"
    clv_path = artifacts_dir / "clv_model_comparison.csv"
    return {
        "production_churn_model": MODEL_STATE["explainer"].model_name,
        "churn_decision_threshold": MODEL_STATE["explainer"].threshold,
        "production_clv_model": MODEL_STATE["clv_model_name"],
        "anomaly_threshold_mse": MODEL_STATE["ae_threshold"],
        "feature_count": len(MODEL_STATE["explainer"].feature_names),
        "churn_leaderboard": pd.read_csv(comp_path).to_dict(orient="records") if comp_path.exists() else [],
        "clv_metrics": pd.read_csv(clv_path).to_dict(orient="records") if clv_path.exists() else [],
    }


@app.get("/customers")
def list_scored_customers(limit: int = 6000, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Fetch persisted customer predictions from DB for dashboard consumption."""
    rows = db.query(CustomerPredictionRecord).limit(limit).all()
    return [
        {
            "customer_id": r.customer_id,
            "country": r.country,
            "recency_days": r.recency_days,
            "frequency": r.frequency,
            "monetary_total": r.monetary_total,
            "engagement_score": r.engagement_score,
            "churn_probability": r.churn_probability,
            "churn_predicted": r.churn_predicted,
            "risk_tier": r.risk_tier,
            "predicted_clv_90d": r.predicted_clv_90d,
            "segment_id": r.segment_id,
            "segment_label": r.segment_label,
            "anomaly_score": r.anomaly_score,
            "is_anomaly": r.is_anomaly,
            "plain_language_explanation": r.plain_language_explanation,
        }
        for r in rows
    ]


@app.post("/predict", response_model=PredictionResponse)
def predict_single(payload: CustomerFeaturesInput, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Score a single customer record with SHAP explanation and persist result."""
    data = payload.model_dump()
    data["Customer ID"] = data.pop("customer_id")
    df = pd.DataFrame([data])
    scored = score_dataframe(df)
    _upsert_predictions(db, scored)
    return scored[0]


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict[str, Any]:
    """Score an uploaded CSV file of customer features and persist predictions."""
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported for batch scoring.")
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    if "customer_id" in df.columns and "Customer ID" not in df.columns:
        df = df.rename(columns={"customer_id": "Customer ID"})
    required = {"Customer ID", "recency_days", "frequency", "monetary_total", "engagement_score"}
    missing = required - set(df.columns)
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required CSV columns: {sorted(missing)}")

    scored = score_dataframe(df)
    _upsert_predictions(db, scored)
    return {"scored_count": len(scored), "predictions": scored} 