"""Unit tests for src.app_core.preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.app_core.config import CANONICAL_FEATURES, S_LEARNER_FEATURES
from src.app_core.preprocessing import (
    prepare_canonical_dataframe,
    prepare_numpy_matrix,
    prepare_s_learner_counterfactuals,
)


def _permuted_df() -> pd.DataFrame:
    cols = list(reversed(CANONICAL_FEATURES))
    data = {c: [1.0, 0.0] if c in ("contract_type", "campaign_eligible") else [10.0, 20.0] for c in cols}
    data["churn_risk"] = [0.2, 0.7]
    data["extra_col"] = ["a", "b"]
    return pd.DataFrame(data)


def test_canonical_reordering_and_dtypes():
    df = _permuted_df()
    X = prepare_canonical_dataframe(df)
    assert tuple(X.columns) == CANONICAL_FEATURES
    assert "extra_col" not in X.columns
    assert X["tenure_months"].dtype == np.int64
    assert X["monthly_spend"].dtype == np.float64


def test_s_learner_counterfactuals_schema():
    X = prepare_canonical_dataframe(_permuted_df())
    X1, X0 = prepare_s_learner_counterfactuals(X)
    assert tuple(X1.columns) == S_LEARNER_FEATURES
    assert tuple(X0.columns) == S_LEARNER_FEATURES
    assert np.all(X1["treatment"].to_numpy() == 1)
    assert np.all(X0["treatment"].to_numpy() == 0)


def test_numpy_matrix_order_matches_canonical():
    X = prepare_canonical_dataframe(_permuted_df())
    arr = prepare_numpy_matrix(X)
    assert arr.shape == (2, 10)
    assert arr.dtype == np.float64
    assert np.allclose(arr[:, 0], X["tenure_months"].to_numpy())


def test_missing_feature_raises():
    df = _permuted_df().drop(columns=["call_minutes"])
    with pytest.raises(ValueError, match="missing columns"):
        prepare_canonical_dataframe(df)
