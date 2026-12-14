"""Unit and end-to-end parity tests for src.app_core.inference."""

import numpy as np
import pandas as pd
import pytest

from src.app_core.config import (
    CP10_FRESH_TEST_PATH,
    CP10_TESTB_PREDS_PATH,
    MODEL_SPECS,
    OperatingMode,
)
from src.app_core.inference import UpliftInferenceService


def test_multi_model_scoring_parity_and_customer_id_alignment():
    svc = UpliftInferenceService()
    testB = pd.read_parquet(CP10_FRESH_TEST_PATH)
    saved = pd.read_parquet(CP10_TESTB_PREDS_PATH)

    batch = svc.score(
        testB,
        model_ids=None,
        mode=OperatingMode.GROUND_TRUTH_BENCHMARK,
        is_validated_benchmark=True,
    )
    assert batch.validation_report.is_valid
    assert np.array_equal(batch.predictions_df["customer_id"].to_numpy(), saved["customer_id"].to_numpy())
    assert len(batch.results) == 5

    for mid, spec in MODEL_SPECS.items():
        diff = float(np.max(np.abs(batch.predictions_df[spec.prediction_col].to_numpy() - saved[spec.prediction_col].to_numpy())))
        assert diff == 0.0, f"Inference service parity failed for {mid}: {diff}"


def test_single_model_scoring_exposes_auxiliary_probabilities():
    svc = UpliftInferenceService()
    sample = pd.read_parquet(CP10_FRESH_TEST_PATH).head(25)
    batch = svc.score(sample, model_ids=["Propensity-OR-LogitBoost"], mode=OperatingMode.PRODUCTION_SCORING)
    assert "pred_p_control" in batch.predictions_df.columns
    assert "pred_p_treatment" in batch.predictions_df.columns
    assert "pred_propensity" in batch.predictions_df.columns
    assert "ood_flag" in batch.predictions_df.columns


def test_invalid_dataframe_raises_clean_value_error():
    svc = UpliftInferenceService()
    bad = pd.read_parquet(CP10_FRESH_TEST_PATH).head(10).drop(columns=["churn_risk"])
    with pytest.raises(ValueError, match="MISSING_FEATURES"):
        svc.score(bad, model_ids=["x_learner"])
