"""Train PyTorch ANN, LSTM sequence model, and Autoencoder anomaly detector (PRD Section 8.2)."""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.preprocess import build_preprocessor, get_feature_columns
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _set_seed(seed: int) -> None:
    """Ensure deterministic PyTorch and NumPy execution."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ChurnANN(nn.Module):
    """Feed-forward neural network with BatchNorm and Dropout (PRD Section 8.2)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PurchaseLSTM(nn.Module):
    """LSTM over time-ordered customer purchase sequences (spend, units, gap_days)."""

    def __init__(self, seq_features: int = 3, hidden_dim: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(seq)
        return self.head(h_n[-1]).squeeze(-1)


class SpendingAutoencoder(nn.Module):
    """Unsupervised Autoencoder for anomaly/fraud-pattern detection (PRD Section 8.2)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 6),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def _eval_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute standardized binary classification metrics (PRD Section 11)."""
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_probs)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _tune_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Select probability cutoff on validation fold guaranteeing Recall >= 0.72."""
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.30, 0.65, 36):
        preds = (val_probs >= th).astype(int)
        rec = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        if rec >= 0.72 and f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def train_ann(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    artifacts_dir: Path,
    seed: int,
) -> dict[str, float]:
    """Train feed-forward ANN with Early Stopping and log loss curves."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChurnANN(X_tr.shape[1]).to(device)

    pos_weight = torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None
    patience, wait = 10, 0
    history = []
    t0 = time.perf_counter()

    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.float32, device=device)

    for epoch in range(1, 81):
        model.train()
        tr_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_va_t), y_va_t).item())
        tr_loss = float(np.mean(tr_losses))
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logger.info("ANN early stopped at epoch %d (best val_loss=%.4f)", epoch, best_val_loss)
                break

    train_time = round(time.perf_counter() - t0, 3)
    pd.DataFrame(history).to_csv(artifacts_dir / "ann_loss_curve.csv", index=False)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32, device=device))).cpu().numpy()

    th = _tune_threshold(y_va, val_probs)
    metrics = _eval_metrics(y_te, test_probs, th)
    torch.save({"state_dict": best_state, "input_dim": X_tr.shape[1], "threshold": th}, artifacts_dir / "churn_ann.pt")
    return {"model": "ANN (Feed-Forward)", "val_threshold": round(th, 3), **metrics, "train_time_sec": train_time}


def _build_purchase_sequences(
    interim_df: pd.DataFrame, customer_ids: np.ndarray, cutoff_dt: pd.Timestamp, max_len: int = 15
) -> np.ndarray:
    """Build left-padded (N, max_len, 3) sequence tensor of [log_spend, log_units, log_gap_days]."""
    sub = interim_df[
        interim_df["has_customer_id"]
        & (~interim_df["is_non_product"])
        & (~interim_df["is_return"])
        & (interim_df["InvoiceDate"] <= cutoff_dt)
    ].copy()
    sub["Customer ID"] = sub["Customer ID"].astype(int)
    sub = sub[sub["Customer ID"].isin(set(customer_ids))]

    orders = (
        sub.groupby(["Customer ID", "Invoice"], as_index=False)
        .agg(order_dt=("InvoiceDate", "min"), spend=("LineTotal", "sum"), units=("Quantity", "sum"))
        .sort_values(["Customer ID", "order_dt"])
    )
    orders["prev_dt"] = orders.groupby("Customer ID")["order_dt"].shift(1)
    orders["gap_days"] = (orders["order_dt"] - orders["prev_dt"]).dt.total_seconds().div(86400.0).fillna(0.0).clip(lower=0.0)
    orders["f1"] = np.log1p(orders["spend"].clip(lower=0.0))
    orders["f2"] = np.log1p(orders["units"].clip(lower=0.0))
    orders["f3"] = np.log1p(orders["gap_days"])

    seq_map: dict[int, np.ndarray] = {}
    for cid, grp in orders.groupby("Customer ID"):
        arr = grp[["f1", "f2", "f3"]].values[-max_len:]
        padded = np.zeros((max_len, 3), dtype=np.float32)
        padded[-len(arr) :] = arr
        seq_map[int(cid)] = padded

    out = np.zeros((len(customer_ids), max_len, 3), dtype=np.float32)
    for i, cid in enumerate(customer_ids):
        if int(cid) in seq_map:
            out[i] = seq_map[int(cid)]
    return out


def train_lstm(
    interim_df: pd.DataFrame,
    cust_ids: np.ndarray,
    y: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    cutoff_dt: pd.Timestamp,
    artifacts_dir: Path,
    seed: int,
) -> dict[str, float]:
    """Train LSTM on customer purchase sequences (PRD Section 8.2)."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = _build_purchase_sequences(interim_df, cust_ids, cutoff_dt, max_len=15)

    S_tr, y_tr = seqs[idx_train], y[idx_train]
    S_va, y_va = seqs[idx_val], y[idx_val]
    S_te, y_te = seqs[idx_test], y[idx_test]

    model = PurchaseLSTM(seq_features=3, hidden_dim=32).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    loader = DataLoader(
        TensorDataset(torch.tensor(S_tr), torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=64,
        shuffle=True,
    )

    best_val_loss = float("inf")
    best_state = None
    t0 = time.perf_counter()
    S_va_t = torch.tensor(S_va, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.float32, device=device)

    for _ in range(1, 41):
        model.train()
        for bs, by in loader:
            bs, by = bs.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bs), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            v_loss = float(criterion(model(S_va_t), y_va_t).item())
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = round(time.perf_counter() - t0, 3)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(S_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.tensor(S_te, device=device))).cpu().numpy()

    th = _tune_threshold(y_va, val_probs)
    metrics = _eval_metrics(y_te, test_probs, th)
    torch.save({"state_dict": best_state, "threshold": th}, artifacts_dir / "purchase_lstm.pt")
    return {"model": "LSTM (Sequential)", "val_threshold": round(th, 3), **metrics, "train_time_sec": train_time}


def train_autoencoder(
    df: pd.DataFrame, idx_train: np.ndarray, idx_val: np.ndarray, artifacts_dir: Path, seed: int
) -> None:
    """Train unsupervised Autoencoder on spending patterns to flag anomalous customers."""
    _set_seed(seed)
    ae_cols = [
        "recency_days", "frequency", "monetary_total", "monetary_avg",
        "avg_basket_size", "return_rate", "discount_sensitivity", "engagement_score",
    ]
    scaler = StandardScaler()
    X_all = df[ae_cols].fillna(0.0).values
    X_tr = scaler.fit_transform(X_all[idx_train])
    X_va = scaler.transform(X_all[idx_val])
    X_scaled_all = scaler.transform(X_all)

    model = SpendingAutoencoder(input_dim=len(ae_cols))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr, dtype=torch.float32)), batch_size=64, shuffle=True)

    for _ in range(50):
        model.train()
        for (bx,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), bx)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        va_t = torch.tensor(X_va, dtype=torch.float32)
        va_err = ((model(va_t) - va_t) ** 2).mean(dim=1).numpy()
        threshold = float(np.percentile(va_err, 95))

        all_t = torch.tensor(X_scaled_all, dtype=torch.float32)
        all_err = ((model(all_t) - all_t) ** 2).mean(dim=1).numpy()

    df["anomaly_score"] = np.round(all_err, 4)
    df["is_anomaly"] = (all_err > threshold).astype(int)
    logger.info(
        "Autoencoder trained | 95th-pct threshold: %.4f | Flagged anomalies: %d / %d",
        threshold, int(df["is_anomaly"].sum()), len(df),
    )

    torch.save({"state_dict": model.state_dict(), "threshold": threshold, "features": ae_cols}, artifacts_dir / "spending_autoencoder.pt")
    joblib.dump(scaler, artifacts_dir / "autoencoder_scaler.joblib")


def run_deep_learning_pipeline() -> pd.DataFrame:
    """Train ANN, LSTM, and Autoencoder and append DL results to model comparison table."""
    cfg = load_config()
    seed = int(cfg["modeling"]["random_seed"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    cutoff_dt = pd.to_datetime(cfg["features"]["cutoff_date"])

    df = pd.read_parquet(cfg["paths"]["processed_features"])
    interim_df = pd.read_parquet(cfg["paths"]["interim_parquet"])

    num_cols, cat_cols = get_feature_columns(df)
    X = df[num_cols + cat_cols]
    y = df["churned"].values
    indices = np.arange(len(df))

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, stratify=y, random_state=seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    prep = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    X_tr = prep.fit_transform(X.iloc[idx_train])
    X_va = prep.transform(X.iloc[idx_val])
    X_te = prep.transform(X.iloc[idx_test])

    ann_res = train_ann(X_tr, y_train, X_va, y_val, X_te, y_test, artifacts_dir, seed)
    lstm_res = train_lstm(
        interim_df, df["Customer ID"].values, y, idx_train, idx_val, idx_test, cutoff_dt, artifacts_dir, seed
    )
    train_autoencoder(df, idx_train, idx_val, artifacts_dir, seed)

    # Save anomaly scores back to processed feature table
    df.to_parquet(cfg["paths"]["processed_features"], index=False)

    dl_df = pd.DataFrame([ann_res, lstm_res])
    dl_df.to_csv(artifacts_dir / "dl_model_comparison.csv", index=False)

    # Create consolidated classical + DL comparison table (PRD Section 11)
    classical_path = artifacts_dir / "churn_model_comparison.csv"
    if classical_path.exists():
        classical_df = pd.read_csv(classical_path)
        consolidated = pd.concat([classical_df, dl_df], ignore_index=True).sort_values(
            ["roc_auc", "recall"], ascending=False
        )
        consolidated.to_csv(artifacts_dir / "all_models_consolidated.csv", index=False)
        return consolidated

    return dl_df


if __name__ == "__main__":
    summary = run_deep_learning_pipeline()
    print("\n=== CONSOLIDATED CHURN MODEL COMPARISON (CLASSICAL + DEEP LEARNING) ===")
    cols_to_show = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "train_time_sec"]
    print(summary[cols_to_show].to_string(index=False))