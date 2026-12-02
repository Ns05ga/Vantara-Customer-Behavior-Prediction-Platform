"""Unit tests for cleaning, validation, segmentation, and explainability modules."""
import pandas as pd
import pytest

from src.data.clean import clean_transactions
from src.data.validate import validate_interim, validate_raw
from src.explainability.explainer import ChurnExplainer
from src.segmentation.cluster import _assign_business_profiles


def test_clean_and_validate_interim() -> None:
    """Verify deduplication, return preservation, non-product flags, and validation."""
    raw = pd.DataFrame([
        ("5001", "85123A", "white hanging heart", 6, "2011-05-01 10:00:00", 2.55, 12345.0, "United Kingdom"),
        ("5001", "85123A", "white hanging heart", 6, "2011-05-01 10:00:00", 2.55, 12345.0, "United Kingdom"),
        ("C5002", "85123A", "WHITE HANGING HEART", -2, "2011-05-02 11:00:00", 2.55, 12345.0, "United Kingdom"),
        ("5003", "POST", "POSTAGE", 1, "2011-05-03 12:00:00", 15.0, 12345.0, "United Kingdom"),
        ("5004", "22423", "DAMAGED", 1, "2011-05-04 13:00:00", 0.0, 12345.0, "United Kingdom"),
    ], columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"])
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])

    cleaned = clean_transactions(raw)
    assert len(cleaned) == 3
    assert cleaned["is_return"].sum() == 1
    assert cleaned["is_non_product"].sum() == 1
    validate_interim(cleaned)


def test_validate_raw_fails_on_missing_columns() -> None:
    """Verify raw schema validator fails loudly on missing required columns."""
    bad_df = pd.DataFrame({"Invoice": ["1"], "Price": [10.0]})
    with pytest.raises(ValueError, match="Schema validation failed"):
        validate_raw(bad_df)


def test_business_profile_assignment() -> None:
    """Verify cluster centroids map to distinct human-readable marketing personas."""
    df_clusters = pd.DataFrame({
        "cluster": [0, 1, 2, 3],
        "recency_days": [10.0, 180.0, 15.0, 210.0],
        "frequency": [12.0, 6.0, 1.0, 1.0],
        "monetary_total": [4500.0, 3200.0, 180.0, 90.0],
    })
    profiles = _assign_business_profiles(df_clusters, "cluster")
    assert profiles[0] == "VIP Loyalists"
    assert profiles[1] == "Lapsed High-Value"
    assert len(set(profiles.values())) == 4


def test_explainer_plain_language() -> None:
    """Verify ChurnExplainer produces valid probability and plain-language summary."""
    exp = ChurnExplainer("models_artifacts")
    sample = pd.DataFrame([{
        "recency_days": 160.0, "frequency": 1, "monetary_total": 50.0, "historical_clv": 50.0,
        "monetary_avg": 50.0, "avg_basket_size": 2.0, "purchase_frequency_trend": -0.2,
        "inter_purchase_std_days": 0.0, "seasonal_concentration": 0.0,
        "cat_affinity_851": 1.0, "cat_affinity_224": 0.0, "cat_affinity_212": 0.0,
        "cat_affinity_221": 0.0, "cat_affinity_207": 0.0, "cat_affinity_848": 0.0,
        "cat_affinity_223": 0.0, "cat_affinity_219": 0.0, "cat_affinity_227": 0.0,
        "cat_affinity_229": 0.0, "return_rate": 0.0, "discount_sensitivity": 0.0,
        "engagement_score": 15.0, "Country": "United Kingdom",
    }])
    res = exp.explain_row(sample)
    assert "churn risk" in res["plain_language_explanation"].lower()
    assert len(res["top_drivers"]) == 4
def test_validate_raw_passes_on_valid_data() -> None:
    """Verify raw schema validator passes when row count, nulls, and dates are valid."""
    from unittest.mock import patch

    valid_df = pd.DataFrame({
        "Invoice": ["5001", "5002"],
        "StockCode": ["85123A", "22423"],
        "Description": ["ITEM A", "ITEM B"],
        "Quantity": [5, 10],
        "InvoiceDate": pd.to_datetime(["2010-06-01", "2011-06-01"]),
        "Price": [2.5, 5.0],
        "Customer ID": [12345.0, 67890.0],
        "Country": ["United Kingdom", "France"],
    })
    mock_cfg = {
        "data_validation": {
            "expected_columns": list(valid_df.columns),
            "min_rows": 2,
            "max_customer_id_null_rate": 0.30,
            "date_min": "2009-12-01",
            "date_max": "2011-12-10",
        }
    }
    with patch("src.data.validate.load_config", return_value=mock_cfg):
        validate_raw(valid_df)
def test_build_preprocessor_scaled_and_unscaled() -> None:
    """Verify scaled and unscaled preprocessors transform numeric and categorical columns."""
    from src.models.preprocess import build_preprocessor

    df_sample = pd.DataFrame({
        "recency_days": [10.0, 50.0, 100.0],
        "frequency": [1, 5, 10],
        "Country": ["United Kingdom", "France", "United Kingdom"],
    })
    prep_scaled = build_preprocessor(["recency_days", "frequency"], ["Country"], scale_numeric=True)
    out_scaled = prep_scaled.fit_transform(df_sample)
    assert out_scaled.shape == (3, 4)

    prep_unscaled = build_preprocessor(["recency_days", "frequency"], ["Country"], scale_numeric=False)
    out_unscaled = prep_unscaled.fit_transform(df_sample)
    assert out_unscaled.shape == (3, 4)
def test_save_preprocessor(tmp_path) -> None:
    """Verify save_preprocessor serializes artifact cleanly."""
    from src.models.preprocess import build_preprocessor, save_preprocessor

    prep = build_preprocessor(["recency_days"], [], scale_numeric=True)
    out = tmp_path / "prep.joblib"
    save_preprocessor(prep, out)
    assert out.exists()