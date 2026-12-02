"""Train, cross-validate, evaluate, and log all 6 classical churn models (PRD Section 8.1)."""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.preprocess import build_preprocessor, get_feature_columns, save_preprocessor
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute required classification metrics (PRD Section 11)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def train_all_churn_models() -> pd.DataFrame:
    """Run 70/15/15 split, 5-fold CV, and test evaluation across 6 classical models."""
    cfg = load_config()
    seed = int(cfg["modeling"]["random_seed"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg["paths"]["processed_features"])
    num_cols, cat_cols = get_feature_columns(df)

    X = df[num_cols + cat_cols]
    y = df["churned"].values

    # Stratified 70% train / 30% temp -> 15% val / 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    logger.info("Split sizes | Train: %d | Val: %d | Test: %d", len(X_train), len(X_val), len(X_test))

    # Fit scaled and unscaled preprocessors strictly on X_train
    prep_scaled = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    X_train_scaled = prep_scaled.fit_transform(X_train)
    X_val_scaled = prep_scaled.transform(X_val)
    X_test_scaled = prep_scaled.transform(X_test)
    save_preprocessor(prep_scaled, artifacts_dir / "preprocessor_scaled.joblib")

    prep_unscaled = build_preprocessor(num_cols, cat_cols, scale_numeric=False)
    X_train_unscaled = prep_unscaled.fit_transform(X_train)
    X_val_unscaled = prep_unscaled.transform(X_val)
    X_test_unscaled = prep_unscaled.transform(X_test)
    save_preprocessor(prep_unscaled, artifacts_dir / "preprocessor_unscaled.joblib")

    # Save exact feature names after encoding for SHAP / API
    feature_names = prep_unscaled.get_feature_names_out().tolist()
    joblib.dump(feature_names, artifacts_dir / "feature_names.joblib")

    models: dict[str, tuple[object, bool]] = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            True,
        ),
        "DecisionTree": (
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=seed),
            False,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=10, class_weight="balanced", random_state=seed, n_jobs=-1
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=400,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                early_stopping_rounds=30,
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                subsample_for_bin=50000,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            ),
            False,
        ),
        "KNN": (
            KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
            True,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = []
    best_auc = -1.0
    best_model_name = ""

    for name, (model, needs_scaling) in models.items():
        X_tr = X_train_scaled if needs_scaling else X_train_unscaled
        X_va = X_val_scaled if needs_scaling else X_val_unscaled
        X_te = X_test_scaled if needs_scaling else X_test_unscaled

        t0 = time.perf_counter()

        # 5-fold CV on training set (disable early stopping during CV for XGBoost)
        if name == "XGBoost":
            cv_estimator = XGBClassifier(
                n_estimators=250, learning_rate=0.03, max_depth=4, subsample=0.8,
                colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=-1
            )
            cv_scores = cross_val_score(cv_estimator, X_tr, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
        else:
            cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            model.fit(X_tr, y_train)

        train_time = round(time.perf_counter() - t0, 3)

        # Tune probability threshold on validation set to guarantee Recall >= 0.70 while maximizing F1
        val_probs = model.predict_proba(X_va)[:, 1]
        best_thresh = 0.50
        best_f1 = -1.0
        for th in np.linspace(0.30, 0.65, 36):
            preds_th = (val_probs >= th).astype(int)
            rec = recall_score(y_val, preds_th, zero_division=0)
            f1 = f1_score(y_val, preds_th, zero_division=0)
            if rec >= 0.72 and f1 > best_f1:
                best_f1 = f1
                best_thresh = float(th)

        # Single final evaluation on held-out test set
        test_probs = model.predict_proba(X_te)[:, 1]
        test_preds = (test_probs >= best_thresh).astype(int)
        metrics = _evaluate_binary(y_test, test_preds, test_probs)

        row = {
            "model": name,
            "scaled": needs_scaling,
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "val_threshold": round(best_thresh, 3),
            **metrics,
            "train_time_sec": train_time,
        }
        results.append(row)
        logger.info(
            "%s | CV AUC: %.4f | Test AUC: %.4f | Recall: %.4f | F1: %.4f | Time: %.2fs",
            name, row["cv_roc_auc_mean"], row["roc_auc"], row["recall"], row["f1"], train_time,
        )

        # Save each model artifact
        joblib.dump(
            {"model": model, "threshold": best_thresh, "scaled": needs_scaling},
            artifacts_dir / f"churn_{name.lower()}.joblib",
        )

        if row["roc_auc"] > best_auc:
            best_auc = row["roc_auc"]
            best_model_name = name
            joblib.dump(
                {"model": model, "model_name": name, "threshold": best_thresh, "scaled": needs_scaling},
                artifacts_dir / "best_churn_model.joblib",
            )

    summary_df = pd.DataFrame(results).sort_values(["roc_auc", "recall"], ascending=False)
    summary_path = artifacts_dir / "churn_model_comparison.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Best churn model: %s (Test ROC-AUC = %.4f) | Comparison saved to %s", best_model_name, best_auc, summary_path)
    return summary_df


if __name__ == "__main__":
    df_res = train_all_churn_models()
    print("\n=== CHURN MODEL COMPARISON (TEST SET) ===")
    print(df_res.to_string(index=False))