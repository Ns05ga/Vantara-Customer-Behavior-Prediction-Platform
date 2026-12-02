"""Point-in-time customer feature engineering pipeline (PRD Section 7)."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _compute_frequency_trend(dates: pd.Series, cutoff_dt: pd.Timestamp) -> float:
    """Compute linear slope of monthly order counts from first order up to cutoff."""
    if len(dates) < 2:
        return 0.0
    months = dates.dt.to_period("M")
    start_m = months.min()
    end_m = cutoff_dt.to_period("M")
    all_months = pd.period_range(start_m, end_m, freq="M")
    if len(all_months) < 2:
        return 0.0
    counts = months.value_counts().reindex(all_months, fill_value=0).values.astype(float)
    x = np.arange(len(counts), dtype=float)
    slope = np.polyfit(x, counts, 1)[0]
    return float(slope)


def _compute_inter_purchase_std(dates: pd.Series) -> float:
    """Compute standard deviation (in days) between consecutive distinct order dates."""
    unique_dates = np.sort(dates.dt.normalize().unique())
    if len(unique_dates) < 3:
        return 0.0
    gaps = np.diff(unique_dates).astype("timedelta64[D]").astype(float)
    return float(np.std(gaps, ddof=1))


def build_customer_features(
    df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp | None = None,
    horizon_days: int | None = None,
    include_targets: bool = True,
) -> pd.DataFrame:
    """
    Build customer-level feature table strictly using transactions <= cutoff_date.

    Args:
        df: Cleaned interim transactions DataFrame.
        cutoff_date: Point-in-time observation cutoff (no feature uses data after this).
        horizon_days: Future window in days used to derive churn and future CLV labels.
        include_targets: Whether to attach ground-truth targets from (cutoff, cutoff + horizon].
    """
    cfg = load_config()["features"]
    cutoff_dt = pd.to_datetime(cutoff_date or cfg["cutoff_date"])
    horizon = int(horizon_days or cfg["prediction_horizon_days"])
    top_n_cat = int(cfg["top_n_categories"])

    logger.info("Building features with strict cutoff <= %s", cutoff_dt.date())

    # Filter to valid Customer IDs
    cust_df = df[df["has_customer_id"] & df["Customer ID"].notna()].copy()
    cust_df["Customer ID"] = cust_df["Customer ID"].astype(int)

    # STRICT POINT-IN-TIME SPLIT: Features only see <= cutoff_dt
    obs_df = cust_df[cust_df["InvoiceDate"] <= cutoff_dt].copy()
    if obs_df.empty:
        raise ValueError(f"No customer transactions found on or before {cutoff_dt}")

    # Separate product lines vs administrative/discount lines
    prod_obs = obs_df[~obs_df["is_non_product"]].copy()
    purchases = prod_obs[~prod_obs["is_return"]].copy()
    returns = prod_obs[prod_obs["is_return"]].copy()

    # Active customers must have at least 1 valid purchase before cutoff
    active_customers = np.sort(purchases["Customer ID"].unique())
    feat = pd.DataFrame({"Customer ID": active_customers})

    # 1. Recency (days since last purchase before cutoff)
    last_purchase = purchases.groupby("Customer ID")["InvoiceDate"].max()
    feat["recency_days"] = (
        (cutoff_dt - feat["Customer ID"].map(last_purchase)).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)

    # 2. Frequency (distinct positive orders)
    freq = purchases.groupby("Customer ID")["Invoice"].nunique()
    feat["frequency"] = feat["Customer ID"].map(freq).fillna(0).astype(int)

    # 3 & 4. Monetary (total net spend, avg order value, historical CLV)
    net_spend = prod_obs.groupby("Customer ID")["LineTotal"].sum()
    gross_spend = purchases.groupby("Customer ID")["LineTotal"].sum()
    feat["monetary_total"] = feat["Customer ID"].map(net_spend).fillna(0.0)
    feat["historical_clv"] = feat["monetary_total"]
    feat["monetary_avg"] = (
        feat["Customer ID"].map(gross_spend).fillna(0.0) / feat["frequency"].clip(lower=1)
    )

    # 5. Average basket size (units per order)
    total_units = purchases.groupby("Customer ID")["Quantity"].sum()
    feat["avg_basket_size"] = (
        feat["Customer ID"].map(total_units).fillna(0.0) / feat["frequency"].clip(lower=1)
    )

    # 6 & 7. Purchase frequency trend (slope) & inter-purchase time variance (std)
    order_dates = (
        purchases[["Customer ID", "Invoice", "InvoiceDate"]]
        .drop_duplicates(subset=["Customer ID", "Invoice"])
        .groupby("Customer ID")["InvoiceDate"]
    )
    trend_map = {cid: _compute_frequency_trend(grp, cutoff_dt) for cid, grp in order_dates}
    std_map = {cid: _compute_inter_purchase_std(grp) for cid, grp in order_dates}
    feat["purchase_frequency_trend"] = feat["Customer ID"].map(trend_map).fillna(0.0)
    feat["inter_purchase_std_days"] = feat["Customer ID"].map(std_map).fillna(0.0)

    # 8. Seasonal purchase concentration (Q4 Oct-Dec spend ratio)
    purchases["is_q4"] = purchases["InvoiceDate"].dt.month.isin([10, 11, 12])
    q4_spend = purchases[purchases["is_q4"]].groupby("Customer ID")["LineTotal"].sum()
    feat["seasonal_concentration"] = (
        feat["Customer ID"].map(q4_spend).fillna(0.0)
        / feat["Customer ID"].map(gross_spend).replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 1.0)

    # 9. Product category affinity vector (top-N StockCode 3-char prefixes)
    purchases["category_code"] = purchases["StockCode"].str.slice(0, 3)
    top_cats = purchases["category_code"].value_counts().head(top_n_cat).index.tolist()
    cat_pivot = (
        purchases[purchases["category_code"].isin(top_cats)]
        .pivot_table(
            index="Customer ID",
            columns="category_code",
            values="LineTotal",
            aggfunc="sum",
            fill_value=0.0,
        )
    )
    cat_share = cat_pivot.div(cat_pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    for cat in top_cats:
        col_name = f"cat_affinity_{cat}"
        feat[col_name] = feat["Customer ID"].map(cat_share[cat]).fillna(0.0) if cat in cat_share else 0.0

    # 10. Return rate (returned units / gross purchased units)
    ret_units = returns.groupby("Customer ID")["Quantity"].sum().abs()
    feat["return_rate"] = (
        feat["Customer ID"].map(ret_units).fillna(0.0)
        / feat["Customer ID"].map(total_units).replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 1.0)

    # 11. Discount/markdown sensitivity (share of invoices with discount code 'D' or 'M')
    disc_invoices = (
        obs_df[obs_df["StockCode"].isin(["D", "M"])]
        .groupby("Customer ID")["Invoice"]
        .nunique()
    )
    all_invoices = obs_df.groupby("Customer ID")["Invoice"].nunique()
    feat["discount_sensitivity"] = (
        feat["Customer ID"].map(disc_invoices).fillna(0.0)
        / feat["Customer ID"].map(all_invoices).replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 1.0)

    # 12. Engagement score (0-100 composite of percentile-ranked R, F, M)
    r_pct = 1.0 - feat["recency_days"].rank(pct=True)
    f_pct = feat["frequency"].rank(pct=True)
    m_pct = feat["monetary_total"].clip(lower=0).rank(pct=True)
    feat["engagement_score"] = ((0.4 * r_pct + 0.3 * f_pct + 0.3 * m_pct) * 100.0).round(2)

    # Primary country (for categorical encoding downstream)
    country_mode = (
        purchases.groupby("Customer ID")["Country"]
        .agg(lambda s: s.mode().iloc[0] if not s.empty else "United Kingdom")
    )
    feat["Country"] = feat["Customer ID"].map(country_mode).fillna("United Kingdom")

    # Attach ground-truth targets from strictly future window (cutoff_dt, cutoff_dt + horizon]
    if include_targets:
        future_end = cutoff_dt + pd.Timedelta(days=horizon)
        fut_df = cust_df[
            (cust_df["InvoiceDate"] > cutoff_dt)
            & (cust_df["InvoiceDate"] <= future_end)
            & (~cust_df["is_non_product"])
        ].copy()

        fut_purchases = fut_df[~fut_df["is_return"]]
        fut_buyers = set(fut_purchases["Customer ID"].unique())

        feat["churned"] = (~feat["Customer ID"].isin(fut_buyers)).astype(int)

        fut_net = fut_df.groupby("Customer ID")["LineTotal"].sum()
        feat["future_clv"] = feat["Customer ID"].map(fut_net).fillna(0.0).clip(lower=0.0)

        fut_purchases = fut_purchases.copy()
        fut_purchases["category_code"] = fut_purchases["StockCode"].str.slice(0, 3)
        top_fut_cat = (
            fut_purchases.groupby(["Customer ID", "category_code"])["LineTotal"]
            .sum()
            .reset_index()
            .sort_values(["Customer ID", "LineTotal"], ascending=[True, False])
            .drop_duplicates("Customer ID")
            .set_index("Customer ID")["category_code"]
        )
        feat["next_purchase_category"] = feat["Customer ID"].map(top_fut_cat).fillna("CHURNED")

        logger.info(
            "Feature matrix built | Customers: %d | Features: %d | Churn rate: %.2f%%",
            len(feat),
            feat.shape[1] - 4,
            feat["churned"].mean() * 100,
        )

    return feat


def run_feature_pipeline() -> Path:
    """Load interim data, build customer features, and save to data/processed/."""
    paths = load_config()["paths"]
    interim_df = pd.read_parquet(paths["interim_parquet"])
    features_df = build_customer_features(interim_df, include_targets=True)

    out_path = Path(paths["processed_features"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(out_path, index=False)
    logger.info("Saved processed customer features to %s", out_path)
    return out_path


if __name__ == "__main__":
    run_feature_pipeline()