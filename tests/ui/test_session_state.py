"""Unit tests for centralized session state defaults and atomic invalidation."""

from __future__ import annotations

import pytest

from app.state import (
    clear_active_dataset,
    get_state,
    init_session_state,
    set_active_dataset,
    set_selected_models,
    set_theme_mode,
)
from src.app_core.config import DEFAULT_MODEL_ID, OperatingMode
from src.app_core.validation import ValidationReport


def test_startup_defaults_dark_theme_and_no_dataset_loaded():
    store = {}
    init_session_state(store)
    assert get_state("theme_mode", store) == "dark"
    assert get_state("active_dataset_key", store) is None
    assert get_state("active_validated_dataset", store) is None
    assert get_state("active_dataset_label", store) == "No dataset loaded"
    assert get_state("primary_model_id", store) == DEFAULT_MODEL_ID
    assert get_state("selected_model_ids", store) == [DEFAULT_MODEL_ID]


def test_theme_toggle_preserves_loaded_results():
    store = {}
    init_session_state(store)
    store["scored_batch"] = "sentinel_batch"
    store["gt_eval_result"] = "sentinel_gt"

    assert set_theme_mode("light", store) == "light"
    assert store["theme_mode"] == "light"
    assert store["scored_batch"] == "sentinel_batch"
    assert store["gt_eval_result"] == "sentinel_gt"

    with pytest.raises(ValueError, match="Unsupported theme mode"):
        set_theme_mode("blue", store)


def test_set_active_dataset_atomically_invalidates_stale_downstream_outputs():
    store = {}
    init_session_state(store)
    store["scored_batch"] = "old_scores"
    store["gt_eval_result"] = "old_gt"
    store["obs_eval_result"] = "old_obs"

    rep = ValidationReport(mode=OperatingMode.PRODUCTION_SCORING, is_valid=True, n_rows=10)
    set_active_dataset(
        dataset_key="upload:prod:abc",
        label="custom.csv",
        source="uploaded_file",
        report=rep,
        validated=object(),  # type: ignore[arg-type]
        state=store,
    )
    assert store["active_dataset_key"] == "upload:prod:abc"
    assert store["active_dataset_label"] == "custom.csv"
    assert store["scored_batch"] is None
    assert store["gt_eval_result"] is None
    assert store["obs_eval_result"] is None

    clear_active_dataset(store)
    assert store["active_dataset_key"] is None
    assert store["active_validated_dataset"] is None
    assert store["theme_mode"] == "dark"  # theme preference preserved


def test_set_selected_models_deduplicates_and_invalidates_only_on_set_change():
    store = {}
    init_session_state(store)
    store["scored_batch"] = "cached"

    # Re-selecting same model via alias does NOT invalidate
    set_selected_models(["X-Learner", "x_learner"], primary_model_id="x_learner", state=store)
    assert store["selected_model_ids"] == ["x_learner"]
    assert store["scored_batch"] == "cached"

    # Adding another model invalidates stale batch
    set_selected_models(["x_learner", "s_learner"], primary_model_id="s_learner", state=store)
    assert store["selected_model_ids"] == ["x_learner", "s_learner"]
    assert store["primary_model_id"] == "s_learner"
    assert store["scored_batch"] is None

    with pytest.raises(ValueError, match="At least one"):
        set_selected_models([], state=store)
