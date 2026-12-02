"""Train and evaluate Customer Lifetime Value (CLV) regression model (PRD Section 8.1 & 11)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBRegressor

from src.models.preprocess import get_feature_columns
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def train_clv_models() -> pd.DataFrame:
    """Train RandomForest and XGBoost regressors for 90-day future CLV prediction."""
    cfg = load_config()
    seed = int(cfg["modeling"]["random_seed"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg["paths"]["processed_features"])
    num_cols, cat_cols = get_feature_columns(df)

    X = df[num_cols + cat_cols]
    y_raw = df["future_clv"].values
    strat_bins = pd.qcut(df["historical_clv"], q=5, labels=False, duplicates="drop")

    X_train, X_temp, y_train, y_temp, _, s_temp = train_test_split(
        X, y_raw, strat_bins, test_size=0.30, stratify=strat_bins, random_state=seed
    )
    _X_val, X_test, _y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=s_temp, random_state=seed
    )

    # Use the shared fitted unscaled preprocessor so feature count matches API & churn models (63 cols)
    prep = joblib.load(artifacts_dir / "preprocessor_unscaled.joblib")
    X_tr = prep.transform(X_train)
    X_te = prep.transform(X_test)

    regressors = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, max_depth=8, min_samples_leaf=10, random_state=seed, n_jobs=-1
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=-1
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    best_r2 = -np.inf

    for name, reg in regressors.items():
        cv_r2 = cross_val_score(reg, X_tr, np.log1p(y_train), cv=kf, scoring="r2", n_jobs=-1)
        reg.fit(X_tr, np.log1p(y_train))

        preds_test = np.expm1(np.clip(reg.predict(X_te), a_min=0.0, a_max=None))
        mae = float(mean_absolute_error(y_test, preds_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds_test)))
        r2 = float(r2_score(y_test, preds_test))

        rows.append({
            "model": name,
            "cv_log_r2": round(float(cv_r2.mean()), 4),
            "test_mae": round(mae, 2),
            "test_rmse": round(rmse, 2),
            "test_r2": round(r2, 4),
        })
        logger.info("%s | Test MAE: %.2f | RMSE: %.2f | R2: %.4f", name, mae, rmse, r2)

        if r2 > best_r2:
            best_r2 = r2
            joblib.dump({"model": reg, "model_name": name, "log_target": True}, artifacts_dir / "best_clv_model.joblib")

    res_df = pd.DataFrame(rows).sort_values("test_r2", ascending=False)
    res_df.to_csv(artifacts_dir / "clv_model_comparison.csv", index=False)
    return res_df


if __name__ == "__main__":
    df_clv = train_clv_models()
    print("\n=== CLV REGRESSION COMPARISON (TEST SET) ===")
    print(df_clv.to_string(index=False))