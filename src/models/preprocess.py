"""Feature preprocessing (encoding & scaling) with artifact persistence."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

TARGET_COLS = {
    "Customer ID",
    "churned",
    "future_clv",
    "next_purchase_category",
    "kmeans_cluster",
    "gmm_cluster",
    "segment_label",
    "anomaly_score",
    "is_anomaly",
}


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) excluding ID and target columns."""
    feature_cols = [c for c in df.columns if c not in TARGET_COLS]
    cat_cols = ["Country"] if "Country" in feature_cols else []
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    """Create ColumnTransformer with optional StandardScaler and OneHotEncoder."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ],
        remainder="drop",
    )


def save_preprocessor(preprocessor: ColumnTransformer, path: Path) -> None:
    """Persist fitted preprocessor artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    logger.info("Saved preprocessor artifact to %s", path)