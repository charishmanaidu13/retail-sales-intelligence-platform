import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rfm_segmentation import segment_customers


@pytest.fixture
def synthetic_rfm():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(n)],
        "recency_days": rng.integers(1, 365, n),
        "frequency": rng.integers(1, 50, n),
        "monetary": rng.uniform(10, 20000, n),
    })


def test_segment_customers_assigns_every_row(synthetic_rfm):
    result, meta = segment_customers(synthetic_rfm.copy())
    assert len(result) == len(synthetic_rfm)
    assert result["segment"].isna().sum() == 0


def test_chosen_k_within_search_range(synthetic_rfm):
    _, meta = segment_customers(synthetic_rfm.copy())
    assert 2 <= meta["k"] <= 7


def test_highest_monetary_customers_are_not_in_lowest_segment(synthetic_rfm):
    result, _ = segment_customers(synthetic_rfm.copy())
    top_spender = result.sort_values("monetary", ascending=False).iloc[0]
    bottom_segment_avg = (
        result.groupby("segment")["monetary"].mean().sort_values().index[0]
    )
    assert top_spender["segment"] != bottom_segment_avg
