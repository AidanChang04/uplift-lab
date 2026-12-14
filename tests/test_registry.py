"""Unit and parity tests for src.app_core.registry."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.app_core.config import (
    CANONICAL_FEATURES,
    CP9_DATASET_PATH,
    CP10_FRESH_TEST_PATH,
    CP10_MANIFEST_PATH,
    CP10_MODELS_DIR,
    CP10_TESTA_PREDS_PATH,
    CP10_TESTB_PREDS_PATH,
    MODEL_SPECS,
)
from src.app_core.registry import ArtifactIntegrityError, ModelRegistry


def test_all_five_models_load_and_verify_sha256():
    reg = ModelRegistry()
    adapters = reg.load_all_models(verify_hash=True)
    assert set(adapters.keys()) == set(MODEL_SPECS.keys())
    for mid, adapter in adapters.items():
        assert adapter.spec.model_id == mid
        assert len(adapter.artifact_sha256) == 64


def test_sha256_mismatch_raises_without_fallback(tmp_path: Path):
    # Copy manifest and corrupt one model file to verify strict SHA-256 rejection
    models_copy = tmp_path / "models"
    models_copy.mkdir()
    bad_file = models_copy / "cp10_dr_learner.joblib"
    bad_file.write_bytes(b"corrupted-bytes")
    manifest_copy = tmp_path / "manifest.json"
    shutil.copyfile(CP10_MANIFEST_PATH, manifest_copy)

    reg = ModelRegistry(models_dir=models_copy, manifest_path=manifest_copy)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        reg.load_model("dr_learner", verify_hash=True)


def test_exact_prediction_parity_testA_and_testB():
    reg = ModelRegistry()
    adapters = reg.load_all_models(verify_hash=True)

    # Test B (fresh untouched 20k holdout) — also test with REVERSED input column order!
    testB_raw = pd.read_parquet(CP10_FRESH_TEST_PATH)
    testB_preds = pd.read_parquet(CP10_TESTB_PREDS_PATH)
    XB_permuted = testB_raw[list(reversed(CANONICAL_FEATURES))].copy()

    # Test A (paired CP9 20k test set)
    cp9_full = pd.read_parquet(CP9_DATASET_PATH)
    testA_raw = cp9_full[cp9_full["split"] == "test"].reset_index(drop=True)
    testA_preds = pd.read_parquet(CP10_TESTA_PREDS_PATH)
    XA = testA_raw[list(CANONICAL_FEATURES)].copy()

    for mid, adapter in adapters.items():
        col = MODEL_SPECS[mid].prediction_col
        resB = adapter.predict(XB_permuted)
        resA = adapter.predict(XA)
        diffB = float(np.max(np.abs(resB.uplift - testB_preds[col].to_numpy())))
        diffA = float(np.max(np.abs(resA.uplift - testA_preds[col].to_numpy())))
        assert diffB == 0.0, f"Test B parity mismatch for {mid}: {diffB}"
        assert diffA == 0.0, f"Test A parity mismatch for {mid}: {diffA}"

        # Verify auxiliary probability bounds where supported
        if adapter.spec.supports_potential_proba:
            assert resB.p_control is not None and resB.p_treatment is not None
            assert np.all((resB.p_control >= 0.0) & (resB.p_control <= 1.0))
            assert np.all((resB.p_treatment >= 0.0) & (resB.p_treatment <= 1.0))
        if adapter.spec.supports_propensity:
            assert resB.propensity is not None
            assert np.all((resB.propensity >= 0.02) & (resB.propensity <= 0.98))
