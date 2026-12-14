"""Unit tests for src.app_core.config."""

import pytest

from src.app_core.config import (
    CANONICAL_FEATURES,
    CP10_FRESH_TEST_PATH,
    CP10_MANIFEST_PATH,
    CP10_MODELS_DIR,
    FEATURE_SPECS,
    MODEL_SPECS,
    S_LEARNER_FEATURES,
    resolve_model_id,
)


def test_canonical_feature_contract():
    assert len(CANONICAL_FEATURES) == 10
    assert set(CANONICAL_FEATURES) == set(FEATURE_SPECS.keys())
    assert S_LEARNER_FEATURES == CANONICAL_FEATURES + ("treatment",)


def test_artifact_paths_exist():
    assert CP10_MANIFEST_PATH.is_file()
    assert CP10_MODELS_DIR.is_dir()
    assert CP10_FRESH_TEST_PATH.is_file()
    for spec in MODEL_SPECS.values():
        assert (CP10_MODELS_DIR / spec.filename).is_file()


def test_resolve_model_id():
    assert resolve_model_id("X-Learner") == "x_learner"
    assert resolve_model_id("Propensity-OR-LogitBoost") == "propensity_or_logit_boost"
    with pytest.raises(KeyError):
        resolve_model_id("unknown_model")
