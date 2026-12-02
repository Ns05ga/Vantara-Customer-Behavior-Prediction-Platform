"""Customer segmentation using K-Means and Gaussian Mixture Models (PRD Section 9)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLUSTER_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_total",
    "avg_basket_size",
    "purchase_frequency_trend",
    "seasonal_concentration",
    "return_rate",
    "engagement_score",
]


def _assign_business_profiles(df: pd.DataFrame, cluster_col: str) -> dict[int, str]:
    """Map numeric cluster IDs to human-readable marketing personas based on R, F, M ranks."""
    summary = df.groupby(cluster_col)[["recency_days", "frequency", "monetary_total"]].mean()
    med_r = summary["recency_days"].median()
    med_f = summary["frequency"].median()
    med_m = summary["monetary_total"].median()

    profiles: dict[int, str] = {}
    used_names: set[str] = set()

    for cid, row in summary.iterrows():
        is_recent = row["recency_days"] <= med_r
        is_freq = row["frequency"] >= med_f
        is_high_val = row["monetary_total"] >= med_m

        if is_recent and is_freq and is_high_val:
            base_name = "VIP Loyalists"
        elif not is_recent and is_high_val:
            base_name = "Lapsed High-Value"
        elif is_recent and not is_freq:
            base_name = "Promising Recent Buyers"
        elif not is_recent and not is_freq:
            base_name = "Dormant Low-Spend"
        else:
            base_name = "Core Steady Shoppers"

        label = base_name if base_name not in used_names else f"{base_name} (Tier {cid})"
        used_names.add(label)
        profiles[int(cid)] = label

    return profiles


def run_segmentation() -> pd.DataFrame:
    """Select optimal k via Silhouette score, fit K-Means and GMM, and save profiles."""
    cfg = load_config()
    seed = int(cfg["modeling"]["random_seed"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg["paths"]["processed_features"])

    # Log-transform skewed monetary/frequency features before scaling for clustering
    X_raw = df[CLUSTER_FEATURES].copy()
    for col in ["frequency", "monetary_total", "avg_basket_size"]:
        X_raw[col] = np.log1p(X_raw[col].clip(lower=0.0))

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Evaluate k = 3..7 using Silhouette score and Davies-Bouldin index
    k_metrics = []
    best_k = 4
    best_sil = -1.0

    for k in range(3, 8):
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels_tmp = km_tmp.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels_tmp))
        db = float(davies_bouldin_score(X_scaled, labels_tmp))
        k_metrics.append({
            "k": k,
            "inertia": round(float(km_tmp.inertia_), 2),
            "silhouette": round(sil, 4),
            "davies_bouldin": round(db, 4),
        })
        if sil > best_sil:
            best_sil = sil
            best_k = k

    k_selection_df = pd.DataFrame(k_metrics)
    k_selection_df.to_csv(artifacts_dir / "kmeans_k_selection.csv", index=False)
    logger.info("Optimal K-Means k=%d selected (Silhouette=%.4f)", best_k, best_sil)

    # Fit final K-Means
    kmeans = KMeans(n_clusters=best_k, n_init=30, random_state=seed)
    df["kmeans_cluster"] = kmeans.fit_predict(X_scaled)

    # Fit Gaussian Mixture Model (GMM) with same k for overlapping cluster comparison
    gmm = GaussianMixture(n_components=best_k, covariance_type="full", random_state=seed)
    df["gmm_cluster"] = gmm.fit_predict(X_scaled)

    gmm_sil = float(silhouette_score(X_scaled, df["gmm_cluster"]))
    gmm_db = float(davies_bouldin_score(X_scaled, df["gmm_cluster"]))

    algo_comp = pd.DataFrame([
        {
            "algorithm": f"KMeans (k={best_k})",
            "silhouette_score": round(best_sil, 4),
            "davies_bouldin_index": round(float(davies_bouldin_score(X_scaled, df["kmeans_cluster"])), 4),
        },
        {
            "algorithm": f"GMM (k={best_k})",
            "silhouette_score": round(gmm_sil, 4),
            "davies_bouldin_index": round(gmm_db, 4),
        },
    ])
    algo_comp.to_csv(artifacts_dir / "clustering_comparison.csv", index=False)

    # Assign human-readable marketing segment labels
    profile_map = _assign_business_profiles(df, "kmeans_cluster")
    df["segment_label"] = df["kmeans_cluster"].map(profile_map)

    # Generate segment summary table for Marketing & Dashboard
    profile_summary = (
        df.groupby(["kmeans_cluster", "segment_label"])
        .agg(
            customer_count=("Customer ID", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary_total=("monetary_total", "mean"),
            avg_engagement_score=("engagement_score", "mean"),
            actual_churn_rate=("churned", "mean"),
        )
        .reset_index()
        .round(2)
    )
    profile_summary.to_csv(artifacts_dir / "segment_profiles.csv", index=False)

    # Save updated customer table with segments and clustering artifacts
    df.to_parquet(cfg["paths"]["processed_features"], index=False)
    joblib.dump(
        {"scaler": scaler, "kmeans": kmeans, "gmm": gmm, "profile_map": profile_map, "features": CLUSTER_FEATURES},
        artifacts_dir / "segmentation_pipeline.joblib",
    )
    logger.info("Saved segmentation pipeline and updated %s", cfg["paths"]["processed_features"])
    return profile_summary


if __name__ == "__main__":
    summary_df = run_segmentation()
    print("\n=== CUSTOMER SEGMENT PROFILES (K-MEANS) ===")
    print(summary_df.to_string(index=False))