"""Unit tests for feature engineering and point-in-time target leakage prevention."""
import pandas as pd

from src.features.build_features import build_customer_features


def _make_sample_transactions() -> pd.DataFrame:
    """Create synthetic cleaned transaction rows spanning before and after cutoff."""
    rows = [
        # Customer 101: active before cutoff, returns after cutoff
        ("1001", "85123A", "ITEM A", 10, "2011-07-01 10:00:00", 2.5, 101, "United Kingdom", True, False, False, False, 25.0),
        ("1002", "85123A", "ITEM A", 5, "2011-08-15 12:00:00", 2.5, 101, "United Kingdom", True, False, False, False, 12.5),
        # Future transaction for Customer 101 (after 2011-09-09 cutoff)
        ("1003", "22423", "ITEM B", 20, "2011-10-10 14:00:00", 10.0, 101, "United Kingdom", True, False, False, False, 200.0),
        # Customer 102: active before cutoff, churns after cutoff
        ("1004", "22423", "ITEM B", 4, "2011-06-10 09:00:00", 5.0, 102, "France", True, False, False, False, 20.0),
    ]
    cols = [
        "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
        "Customer ID", "Country", "has_customer_id", "is_return", "is_non_product",
        "is_outlier", "LineTotal",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def test_no_target_leakage_across_cutoff() -> None:
    """Mutating transactions after cutoff_date must not change any feature column."""
    df_base = _make_sample_transactions()
    df_mutated = df_base.copy()

    # Massively alter post-cutoff transaction for Customer 101
    df_mutated.loc[df_mutated["Invoice"] == "1003", "Quantity"] = 99999
    df_mutated.loc[df_mutated["Invoice"] == "1003", "LineTotal"] = 999990.0

    feat_base = build_customer_features(df_base, cutoff_date="2011-09-09", include_targets=False)
    feat_mutated = build_customer_features(df_mutated, cutoff_date="2011-09-09", include_targets=False)

    pd.testing.assert_frame_equal(feat_base, feat_mutated)


def test_churn_and_future_clv_labels() -> None:
    """Verify churn label and future CLV are computed strictly from post-cutoff window."""
    df = _make_sample_transactions()
    feat = build_customer_features(df, cutoff_date="2011-09-09", horizon_days=90, include_targets=True)
    feat = feat.set_index("Customer ID")

    # Customer 101 bought in Oct 2011 -> churned == 0, future_clv == 200.0
    assert feat.loc[101, "churned"] == 0
    assert feat.loc[101, "future_clv"] == 200.0

    # Customer 102 had no orders after Sep 9 -> churned == 1, future_clv == 0.0
    assert feat.loc[102, "churned"] == 1
    assert feat.loc[102, "future_clv"] == 0.0