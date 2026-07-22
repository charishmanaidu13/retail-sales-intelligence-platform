"""
Unit tests for the ETL cleaning logic. Run: pytest tests/
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.etl import clean


@pytest.fixture
def dirty_df():
    return pd.DataFrame({
        "order_id": ["ORD-1", "ORD-1", "ORD-2", "ORD-3", "ORD-4"],
        "order_date": ["2024-01-01", "2024-01-01", "2024-01-02", "N/A", "2024-01-03"],
        "customer_id": ["C1", "C1", "C2", "C3", "C4"],
        "region": [" north ", " north ", None, "South", "East"],
        "product_id": ["P1", "P1", "P2", "P3", "P4"],
        "category": ["Electronics", "Electronics", "Apparel", "Beauty", "Home & Kitchen"],
        "quantity": [2, 2, -3, 1, 5],
        "unit_price": [10.0, 10.0, 20.0, None, 15.0],
    })


def test_removes_exact_duplicates(dirty_df):
    result = clean(dirty_df.copy())
    assert len(result[result["order_id"] == "ORD-1"]) == 1


def test_drops_unparseable_dates(dirty_df):
    result = clean(dirty_df.copy())
    assert "ORD-3" not in result["order_id"].values


def test_normalizes_region_whitespace_and_case(dirty_df):
    result = clean(dirty_df.copy())
    row = result[result["order_id"] == "ORD-1"].iloc[0]
    assert row["region"] == "North"


def test_negative_quantity_corrected_not_dropped(dirty_df):
    result = clean(dirty_df.copy())
    row = result[result["order_id"] == "ORD-2"]
    assert len(row) == 1
    assert row.iloc[0]["quantity"] > 0


def test_revenue_recomputed_after_cleaning(dirty_df):
    result = clean(dirty_df.copy())
    for _, row in result.iterrows():
        assert row["revenue"] == pytest.approx(row["quantity"] * row["unit_price"], rel=1e-6)


def test_no_nulls_in_critical_columns_after_cleaning(dirty_df):
    result = clean(dirty_df.copy())
    for col in ["customer_id", "product_id", "category", "unit_price", "region"]:
        assert result[col].isna().sum() == 0
