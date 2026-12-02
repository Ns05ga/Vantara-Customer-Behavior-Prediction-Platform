"""SHAP, LIME, Partial Dependence Plots, and plain-language explanation generator (PRD Section 10)."""
from pathlib import Path

import joblib
import matplotlib
from lime.lime_tabular import LimeTabularExplainer

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import PartialDependenceDisplay

from src.models.preprocess import get_feature_columns
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_LABELS: dict[str, str] = {
    "num__recency_days": "days since last purchase",
    "num__frequency": "total order count",
    "num__monetary_total": "total net spend",
    "num__historical_clv": "historical lifetime value",
    "num__monetary_avg": "average order value",
    "num__avg_basket_size": "average basket size",
    "num__purchase_frequency_trend": "order frequency trend",
    "num__inter_purchase_std_days": "days-between-orders variability",
    "num__seasonal_concentration": "Q4 seasonal spend share",
    "num__return_rate": "product return rate",
    "num__discount_sensitivity": "discount usage rate",
    "num__engagement_score": "composite engagement score",
}


def _clean_feat_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature name to human-readable label."""
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    return raw_name.replace("num__", "").replace("cat__Country_", "country: ").replace("_", " ")


class ChurnExplainer:
    """Reusable SHAP + plain-language explainer for API, dashboard, and reporting."""

    def __init__(self, artifacts_dir: str | Path = "models_artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        bundle = joblib.load(self.artifacts_dir / "best_churn_model.joblib")
        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.threshold = float(bundle["threshold"])
        self.scaled = bool(bundle["scaled"])

        prep_file = "preprocessor_scaled.joblib" if self.scaled else "preprocessor_unscaled.joblib"
        self.preprocessor = joblib.load(self.artifacts_dir / prep_file)
        self.feature_names: list[str] = joblib.load(self.artifacts_dir / "feature_names.joblib")
        self.explainer = shap.TreeExplainer(self.model)

    def transform(self, df_features: pd.DataFrame) -> np.ndarray:
        """Transform raw feature DataFrame using persisted preprocessor."""
        df_in = df_features.copy()
        if hasattr(self.preprocessor, "feature_names_in_"):
            for col in self.preprocessor.feature_names_in_:
                if col not in df_in.columns:
                    df_in[col] = 0.0 if col != "Country" else "United Kingdom"
            return self.preprocessor.transform(df_in[list(self.preprocessor.feature_names_in_)])
        num_cols, cat_cols = get_feature_columns(df_in)
        return self.preprocessor.transform(df_in[num_cols + cat_cols])

    def explain_row(self, row_df: pd.DataFrame) -> dict[str, object]:
        """Compute churn probability, top SHAP drivers, and plain-language summary for 1 customer."""
        X_enc = self.transform(row_df)
        prob = float(self.model.predict_proba(X_enc)[0, 1])
        shap_vals = self.explainer.shap_values(X_enc)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        sv = np.asarray(shap_vals)[0]

        top_idx = np.argsort(np.abs(sv))[::-1][:4]
        drivers = []
        for idx in top_idx:
            fname = self.feature_names[idx]
            val = float(X_enc[0, idx])
            impact = float(sv[idx])
            drivers.append({
                "feature": fname,
                "label": _clean_feat_name(fname),
                "value": round(val, 2),
                "shap_value": round(impact, 4),
                "direction": "increases_risk" if impact > 0 else "decreases_risk",
            })

        risk_tier = "High" if prob >= self.threshold else ("Medium" if prob >= 0.35 else "Low")
        pos_reasons = [f"{d['label']} ({d['value']}, +{d['shap_value']:.2f})" for d in drivers if d["shap_value"] > 0][:2]
        neg_reasons = [f"{d['label']} ({d['value']}, {d['shap_value']:.2f})" for d in drivers if d["shap_value"] < 0][:1]

        summary = f"{risk_tier} churn risk ({prob:.1%} probability). "
        if pos_reasons:
            summary += f"Primary risk drivers: {', '.join(pos_reasons)}. "
        if neg_reasons:
            summary += f"Offsetting retention signal: {neg_reasons[0]}."

        return {
            "churn_probability": round(prob, 4),
            "churn_predicted": int(prob >= self.threshold),
            "risk_tier": risk_tier,
            "plain_language_explanation": summary.strip(),
            "top_drivers": drivers,
        }


def generate_explainability_artifacts() -> None:
    """Generate SHAP plots, LIME comparison, and PDPs required by PRD Section 10."""
    cfg = load_config()
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg["paths"]["processed_features"])
    exp = ChurnExplainer(artifacts_dir)
    X_enc = exp.transform(df)
    probs = exp.model.predict_proba(X_enc)[:, 1]

    # 1. Global SHAP summary plot
    shap_values = exp.explainer.shap_values(X_enc)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_enc, feature_names=exp.feature_names, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(docs_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved global SHAP summary plot to docs/shap_summary.png")

    # 2. Three representative individual customers: high-risk, borderline, low-risk
    high_idx = int(np.argmax(probs))
    borderline_idx = int(np.argmin(np.abs(probs - exp.threshold)))
    low_idx = int(np.argmin(probs))

    base_val = exp.explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val)[-1])

    for label, idx in [("high_risk", high_idx), ("borderline", borderline_idx), ("low_risk", low_idx)]:
        explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=base_val,
            data=X_enc[idx],
            feature_names=exp.feature_names,
        )
        plt.figure(figsize=(9, 5))
        shap.plots.waterfall(explanation, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(docs_dir / f"shap_customer_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()
        res = exp.explain_row(df.iloc[[idx]])
        logger.info("Customer %s (%s): %s", df.iloc[idx]["Customer ID"], label, res["plain_language_explanation"])

    # 3. LIME local explanation on the high-risk customer vs SHAP
    lime_exp = LimeTabularExplainer(
        training_data=X_enc,
        feature_names=exp.feature_names,
        class_names=["Retained", "Churned"],
        mode="classification",
        random_state=int(cfg["modeling"]["random_seed"]),
    )
    lime_res = lime_exp.explain_instance(X_enc[high_idx], exp.model.predict_proba, num_features=10)
    lime_df = pd.DataFrame(lime_res.as_list(), columns=["lime_rule", "lime_weight"])
    lime_df.to_csv(artifacts_dir / "shap_vs_lime_comparison.csv", index=False)
    logger.info("Saved LIME vs SHAP comparison table to %s", artifacts_dir / "shap_vs_lime_comparison.csv")

    # 4. Partial Dependence Plots for top 3 features
    top_features = ["num__recency_days", "num__frequency", "num__monetary_total"]
    feat_indices = [exp.feature_names.index(f) for f in top_features if f in exp.feature_names]
    _fig, ax = plt.subplots(figsize=(12, 4))
    PartialDependenceDisplay.from_estimator(
        exp.model,
        X_enc,
        features=feat_indices,
        feature_names=exp.feature_names,
        ax=ax,
    )
    plt.tight_layout()
    plt.savefig(docs_dir / "pdp_top_features.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved Partial Dependence Plots to docs/pdp_top_features.png")


if __name__ == "__main__":
    generate_explainability_artifacts()