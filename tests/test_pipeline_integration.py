"""Phase 3 full end-to-end pipeline, artifact integrity, error path, and exact parity tests."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.app_core.config import (
    CANONICAL_FEATURES,
    CP9_DATASET_PATH,
    CP10_FRESH_TEST_PATH,
    CP10_MANIFEST_PATH,
    CP10_TESTA_PREDS_PATH,
    CP10_TESTB_PREDS_PATH,
    MODEL_SPECS,
    OperatingMode,
)
from src.app_core.inference import PredictionIntegrityError, UpliftInferenceService
from src.app_core.policy import CampaignEconomics, find_profit_maximising_policy, simulate_policy_curve
from src.app_core.ranking import rank_customers, summarize_uplift_deciles
from src.app_core.registry import (
    ArtifactIntegrityError,
    BaseUpliftAdapter,
    ModelRegistry,
    PredictionResult,
)
from src.app_core.validation import load_validated_benchmark


def test_full_end_to_end_pipeline_reversed_columns_and_determinism():
    """Raw input (reversed cols + extra CRM col + string IDs) -> validate -> score all 5 -> rank -> policy."""
    raw = pd.read_parquet(CP10_FRESH_TEST_PATH).head(80).copy()
    # Keep canonical features in reversed order + string customer IDs + unexpected CRM metadata
    cols_reversed = list(reversed(CANONICAL_FEATURES))
    df_in = raw[cols_reversed].copy()
    df_in["customer_id"] = [f"TEL_{int(cid)}" for cid in raw["customer_id"]]
    df_in["crm_tier"] = "gold"

    svc = UpliftInferenceService()
    batch1 = svc.score(df_in, model_ids=None, mode=OperatingMode.PRODUCTION_SCORING)
    batch2 = svc.score(df_in, model_ids=None, mode=OperatingMode.PRODUCTION_SCORING)

    # Validation passed with explicit extra-column info note
    assert batch1.validation_report.is_valid
    assert any(n.code == "EXTRA_COLUMNS_IGNORED" for n in batch1.validation_report.info_notes)

    # All 5 models present and aligned to customer_id
    expected_cols = {"customer_id", "ood_flag"} | {s.prediction_col for s in MODEL_SPECS.values()}
    assert set(batch1.predictions_df.columns) == expected_cols
    assert list(batch1.predictions_df["customer_id"]) == list(df_in["customer_id"])

    # Bit-for-bit deterministic across repeated scoring calls
    pd.testing.assert_frame_equal(batch1.predictions_df, batch2.predictions_df)

    # Ranking -> Decile summary -> Policy simulation for every model
    econ = CampaignEconomics(conversion_value=60.0, contact_cost=0.50, offer_cost=0.25)
    for mid, spec in MODEL_SPECS.items():
        uplift = batch1.results[mid].uplift
        ranked = rank_customers(uplift, customer_ids=batch1.validated_dataset.customer_ids)
        assert list(ranked["customer_id"]) == list(df_in["customer_id"])
        assert set(ranked["uplift_rank"]) == set(range(1, len(df_in) + 1))

        dec_sum = summarize_uplift_deciles(ranked)
        assert int(dec_sum["customers"].sum()) == len(df_in)

        curve = simulate_policy_curve(uplift, budget_pcts=(0.0, 20.0, 50.0, 100.0), economics=econ)
        assert len(curve) == 4
        assert (curve["outcome_basis"] == "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED").all()

        opt = find_profit_maximising_policy(uplift, economics=econ)
        assert opt.model_est_net_return >= curve["model_est_net_return"].max() - 1e-12


def test_single_row_end_to_end_pipeline_all_five_models():
    """Verify 1-row batch scores cleanly across all 5 frozen models -> rank -> policy."""
    one_row = pd.read_parquet(CP10_FRESH_TEST_PATH).head(1)[list(CANONICAL_FEATURES)].copy()
    svc = UpliftInferenceService()
    batch = svc.score(one_row, model_ids=None, mode=OperatingMode.PRODUCTION_SCORING)
    assert len(batch.predictions_df) == 1
    for mid, res in batch.results.items():
        assert res.uplift.shape == (1,) and np.isfinite(res.uplift).all()
        ranked = rank_customers(res.uplift, customer_ids=batch.validated_dataset.customer_ids)
        assert len(ranked) == 1 and int(ranked.loc[0, "uplift_rank"]) == 1
        sim = simulate_policy_curve(res.uplift, budget_pcts=(0.0, 100.0))
        assert list(sim["customers_targeted"]) == [0, 1]


def test_invalid_model_names_duplicate_aliases_and_missing_or_wrong_type_artifacts(tmp_path: Path):
    svc = UpliftInferenceService()
    sample = pd.read_parquet(CP10_FRESH_TEST_PATH).head(10)

    # Invalid model names & empty model_ids list
    with pytest.raises(KeyError, match="Unsupported model identifier"):
        svc.score(sample, model_ids=["not_a_model"])
    with pytest.raises(ValueError, match="At least one model_id"):
        svc.score(sample, model_ids=[])

    # Duplicate aliases deduplicated while preserving single-model auxiliary outputs
    batch_dup = svc.score(sample, model_ids=["x_learner", "X-Learner"])
    assert list(batch_dup.results.keys()) == ["x_learner"]
    assert "pred_propensity" in batch_dup.predictions_df.columns

    # Missing model file raises ArtifactIntegrityError regardless of verify_hash
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    manifest_copy = tmp_path / "manifest.json"
    shutil.copyfile(CP10_MANIFEST_PATH, manifest_copy)
    reg_missing = ModelRegistry(models_dir=empty_dir, manifest_path=manifest_copy)
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        reg_missing.load_model("s_learner", verify_hash=True)
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        reg_missing.load_model("s_learner", verify_hash=False)

    # Wrong artifact type (valid joblib file but wrong object) raises ArtifactIntegrityError
    wrong_path = empty_dir / "cp10_t_learner.joblib"
    joblib.dump({"unexpected_key": 42}, wrong_path)
    with pytest.raises(ArtifactIntegrityError, match="missing valid LGBMClassifier"):
        reg_missing.load_model("t_learner", verify_hash=False)


class _FaultyAdapter(BaseUpliftAdapter):
    def __init__(self, payload: Any) -> None:
        self._payload = payload
        super().__init__(spec=MODEL_SPECS["dr_learner"], artifact=object(), artifact_sha256="0" * 64)

    def _validate_artifact(self) -> None:
        return None

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        return self._payload


class _FakeRegistry(ModelRegistry):
    def __init__(self, adapter: BaseUpliftAdapter) -> None:
        super().__init__()
        self._adapter = adapter

    def load_model(self, model_id: str, verify_hash: bool = True) -> BaseUpliftAdapter:
        return self._adapter


@pytest.mark.parametrize(
    "bad_result,match_text",
    [
        (PredictionResult("dr_learner", "DR-Learner", np.array([0.1, np.nan, 0.0])), "NaN or Inf"),
        (PredictionResult("dr_learner", "DR-Learner", np.array([0.1, np.inf, 0.0])), "NaN or Inf"),
        (PredictionResult("dr_learner", "DR-Learner", np.array([0.1, 0.2])), "shape"),
        (PredictionResult("dr_learner", "DR-Learner", np.array([[0.1], [0.2], [0.3]])), "shape"),
        (PredictionResult("dr_learner", "DR-Learner", np.array([1.2, 0.0, 0.0])), "outside theoretical"),
        (
            PredictionResult(
                "dr_learner", "DR-Learner", np.array([0.1, 0.1, 0.1]), p_control=np.array([-0.1, 0.5, 0.5])
            ),
            "outside \\[0, 1\\]",
        ),
        (
            PredictionResult(
                "dr_learner", "DR-Learner", np.array([0.1, 0.1, 0.1]), propensity=np.array([0.5, 1.5, 0.5])
            ),
            "outside \\[0, 1\\]",
        ),
        (PredictionResult("dr_learner", "DR-Learner", [0.1, 0.2, 0.3]), "shape"),  # type: ignore[arg-type]
    ],
)
def test_malformed_model_predictions_raise_prediction_integrity_error(bad_result, match_text):
    sample = pd.read_parquet(CP10_FRESH_TEST_PATH).head(3)
    svc = UpliftInferenceService(registry=_FakeRegistry(_FaultyAdapter(bad_result)))
    with pytest.raises(PredictionIntegrityError, match=match_text):
        svc.score(sample, model_ids=["dr_learner"])


def test_registry_verified_benchmarks_reproduce_exact_zero_parity_testA_and_testB():
    """End-to-end exact parity check via load_validated_benchmark + UpliftInferenceService (target max_abs_diff == 0.0)."""
    svc = UpliftInferenceService()

    for benchmark_id, preds_path in (
        ("cp9_paired_testA", CP10_TESTA_PREDS_PATH),
        ("cp10_fresh_holdout_testB", CP10_TESTB_PREDS_PATH),
    ):
        rep, validated = load_validated_benchmark(benchmark_id)
        assert rep.is_valid and validated.is_registry_verified_benchmark
        saved = pd.read_parquet(preds_path)

        batch = svc.score(validated, model_ids=None)
        assert np.array_equal(batch.predictions_df["customer_id"].to_numpy(), saved["customer_id"].to_numpy())
        for mid, spec in MODEL_SPECS.items():
            diff = float(
                np.max(np.abs(batch.predictions_df[spec.prediction_col].to_numpy() - saved[spec.prediction_col].to_numpy()))
            )
            assert diff == 0.0, f"{benchmark_id} parity failed for {mid}: {diff}"
