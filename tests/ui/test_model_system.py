"""Comprehensive Phase 4C Checkpoint 4 tests for Model & System governance page and services."""

from __future__ import annotations

import importlib.metadata
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app.services.system_service as sys_svc
from app.services import (
    DEMO_BENCHMARK_ID,
    build_system_health_table,
    get_application_version,
    get_architecture_layers,
    get_benchmark_integrity_table,
    get_feature_schema_table,
    get_frozen_manifest,
    get_inference_pipeline_stages,
    get_model_integrity_table,
    get_runtime_environment_table,
    load_registered_benchmark,
    make_sample_csv_template,
    score_dataset,
    validate_uploaded_dataset,
)
from app.state import init_session_state, set_active_dataset
from src.app_core.config import (
    CANONICAL_FEATURES,
    CP10_MANIFEST_PATH,
    FEATURE_SPECS,
    MODEL_SPECS,
    PROJECT_ROOT,
    VALIDATED_BENCHMARK_DATASETS,
    OperatingMode,
)
from src.app_core.registry import ModelRegistry

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def test_all_five_models_represented_with_exact_backend_metadata_and_safe_paths():
    mod_df = get_model_integrity_table()
    assert len(mod_df) == 5
    assert list(mod_df["model_id"]) == list(MODEL_SPECS.keys())
    assert (mod_df["Status"] == "PASS").all()
    assert (mod_df["Verification_State"] == "Verified").all()
    assert (mod_df["Artifact_Origin"] == "Frozen CP10 Research Artifact").all()
    assert (mod_df["Expected_SHA256"] == mod_df["Actual_SHA256"]).all()

    by_id = mod_df.set_index("model_id")
    for mid, spec in MODEL_SPECS.items():
        assert by_id.loc[mid, "Model"] == spec.display_name
        assert int(by_id.loc[mid, "Selected_Rounds"]) == spec.selected_rounds
        assert bool(by_id.loc[mid, "Potential_Proba"]) is spec.supports_potential_proba
        assert bool(by_id.loc[mid, "Propensity"]) is spec.supports_propensity
        # Relative path only — never expose absolute host path
        rel_p = str(by_id.loc[mid, "Relative_Path"])
        assert str(PROJECT_ROOT) not in rel_p
        assert not rel_p.startswith("C:") and not rel_p.startswith("/")


def test_artifact_and_benchmark_integrity_failure_states(tmp_path: Path):
    """Tampered or missing model & benchmark files must explicitly report FAIL / Failed (never warning/pass)."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    manifest_copy = tmp_path / "manifest.json"
    shutil.copyfile(CP10_MANIFEST_PATH, manifest_copy)
    # Tamper DR-Learner; leave the other 4 files missing
    (models_dir / "cp10_dr_learner.joblib").write_bytes(b"tampered-payload")

    bad_reg = ModelRegistry(models_dir=models_dir, manifest_path=manifest_copy)
    mod_df = get_model_integrity_table(registry=bad_reg)
    assert (mod_df["Status"] == "FAIL").all()
    assert (mod_df["Verification_State"] == "Failed").all()

    by_id = mod_df.set_index("model_id")
    assert by_id.loc["dr_learner", "Actual_SHA256"] != by_id.loc["dr_learner", "Expected_SHA256"]
    assert by_id.loc["s_learner", "Actual_SHA256_Prefix"] == "MISSING"
    # Even on failure, host PROJECT_ROOT must not leak into Detail
    for detail in mod_df["Detail"]:
        assert str(PROJECT_ROOT) not in str(detail)

    # Benchmark integrity failures: tampered file + missing file
    tampered_bench = tmp_path / "tampered.parquet"
    tampered_bench.write_bytes(b"corrupt")
    fake_bench_reg = {
        "cp10_fresh_holdout_testB": {
            **VALIDATED_BENCHMARK_DATASETS["cp10_fresh_holdout_testB"],
            "path": tampered_bench,
        },
        "cp9_paired_testA": {
            **VALIDATED_BENCHMARK_DATASETS["cp9_paired_testA"],
            "path": tmp_path / "does_not_exist.parquet",
        },
    }
    bench_df = get_benchmark_integrity_table(benchmark_registry=fake_bench_reg)
    assert (bench_df["Status"] == "FAIL").all()
    assert (bench_df["Verification_State"] == "Failed").all()
    b_by_id = bench_df.set_index("benchmark_id")
    assert "mismatch" in str(b_by_id.loc["cp10_fresh_holdout_testB", "Detail"]).lower()
    assert "missing" in str(b_by_id.loc["cp9_paired_testA", "Detail"]).lower()
    assert str(tmp_path) not in str(b_by_id.loc["cp9_paired_testA", "Detail"])


def test_feature_schema_pipeline_and_architecture_match_backend_definitions():
    schema_df = get_feature_schema_table()
    assert len(schema_df) == 10
    assert list(schema_df["Feature"]) == list(CANONICAL_FEATURES)
    assert list(schema_df["Order"]) == list(range(1, 11))
    assert schema_df["Required"].all()
    for _, row in schema_df.iterrows():
        sp = FEATURE_SPECS[row["Feature"]]
        assert row["Expected_Type"] == sp.kind
        assert abs(float(row["CP9_Train_Mean"]) - round(sp.train_mean, 4)) < 1e-9

    stages = get_inference_pipeline_stages()
    assert len(stages) == 8
    assert [s["stage"] for s in stages] == [str(i) for i in range(1, 9)]
    assert any("validation.py" in s["module"] for s in stages)
    assert any("preprocessing.py" in s["module"] for s in stages)
    assert any("registry.py" in s["module"] for s in stages)
    assert any("policy.py" in s["module"] for s in stages)

    arch_df = get_architecture_layers()
    assert len(arch_df) == 6
    # Verify no invented cloud/DB claims
    joined_arch = " ".join(arch_df["Responsibility"].astype(str)).lower()
    assert "no database" in joined_arch
    assert "kubernetes" not in joined_arch and "aws" not in joined_arch


def test_system_health_states_graceful_missing_metadata_and_no_secret_leaks(monkeypatch):
    """Verify Verified / Available / Not loaded / Not applicable / Failed states and zero secret/path leaks."""
    monkeypatch.setenv("UPLIFT_LAB_TOP_SECRET_TOKEN", "SUPER_SECRET_VALUE_99999")

    mod_ok = get_model_integrity_table()
    bench_ok = get_benchmark_integrity_table()

    # 1. Idle state (no dataset loaded)
    store = {}
    init_session_state(store)
    h_idle = build_system_health_table(store, mod_ok, bench_ok).set_index("Check")
    assert h_idle.loc["Model Registry & Artifact SHA-256", "State"] == "Verified"
    assert h_idle.loc["Registered Synthetic Benchmarks SHA-256", "State"] == "Verified"
    assert h_idle.loc["Active Dataset & Source", "State"] == "Not loaded"
    assert h_idle.loc["Active Dataset Dimensions", "State"] == "Not applicable"
    assert h_idle.loc["Latest Scoring Status", "State"] == "Not loaded"
    assert h_idle.loc["Latest Scoring Duration", "State"] == "Not applicable"

    # 2. Failed upload validation state
    df_bad, _ = make_sample_csv_template(n_rows=10, seed=1)
    df_bad = df_bad.drop(columns=["tenure_months"])
    rep_bad, val_bad, key_bad = validate_uploaded_dataset(df_bad, mode=OperatingMode.PRODUCTION_SCORING)
    set_active_dataset(dataset_key=key_bad, label="bad.csv", source="uploaded_file", report=rep_bad, validated=val_bad, state=store)
    h_bad = build_system_health_table(store, mod_ok, bench_ok).set_index("Check")
    assert h_bad.loc["Active Dataset & Source", "State"] == "Failed"
    assert h_bad.loc["Active Dataset Dimensions", "State"] == "Not applicable"

    # 3. Verified benchmark + scored batch -> Verified dataset + Available scoring & latency
    rep_b, val_b, key_b, label_b = load_registered_benchmark(DEMO_BENCHMARK_ID)
    set_active_dataset(dataset_key=key_b, label=label_b, source="registered_benchmark", report=rep_b, validated=val_b, state=store)
    batch = score_dataset(val_b, model_ids=["x_learner"])
    store["scored_batch"] = batch
    h_scored = build_system_health_table(store, mod_ok, bench_ok).set_index("Check")
    assert h_scored.loc["Active Dataset & Source", "State"] == "Verified"
    assert h_scored.loc["Active Dataset Dimensions", "State"] == "Available"
    assert h_scored.loc["Latest Scoring Status", "State"] == "Available"
    assert h_scored.loc["Latest Scoring Duration", "State"] == "Available"
    assert "ms total" in str(h_scored.loc["Latest Scoring Duration", "Detail"])

    # 4. Graceful handling of unavailable package/app metadata
    env_missing = get_runtime_environment_table(packages=["streamlit", "nonexistent_package_xyz_123"])
    by_pkg = env_missing.set_index("Component")
    assert by_pkg.loc["nonexistent_package_xyz_123", "Version"] == "Unavailable"

    orig_ver = importlib.metadata.version

    def _raise_for_app(name: str) -> str:
        if name == "telecom-uplift-modelling":
            raise importlib.metadata.PackageNotFoundError(name)
        return orig_ver(name)

    monkeypatch.setattr(sys_svc.importlib.metadata, "version", _raise_for_app)
    assert get_application_version() == "Unavailable"

    # 5. Zero secrets or absolute host paths leaked anywhere in displayed tables
    for df_check in (mod_ok, bench_ok, h_scored.reset_index(), env_missing, get_architecture_layers()):
        blob = df_check.to_string()
        assert "SUPER_SECRET_VALUE_99999" not in blob
        assert "UPLIFT_LAB_TOP_SECRET_TOKEN" not in blob
        assert str(PROJECT_ROOT) not in blob


def test_apptest_model_system_workflow_parity_audit_and_dual_theme():
    """End-to-end AppTest workflow on Model & System: tabs, re-verify, Test A/B parity audit, Dark & Light."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Navigate to Model & System from Overview
    at.button(key="overview_goto_model_system").click().run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert any("Frozen Research Artifacts" in m.value for m in at.markdown)
    assert any("Local Batch Application" in m.value for m in at.markdown)

    # Confirm no absolute local host path leaks into rendered markdown
    for md in at.markdown:
        assert str(PROJECT_ROOT) not in md.value

    # Re-verify SHA-256 digests cleanly
    at.button(key="ms_reverify_btn").click().run()
    assert not at.exception

    # Run on-demand Frozen Test A & Test B Parity Audit -> PASS with exact 0.0
    at.button(key="ms_run_parity_btn").click().run()
    assert not at.exception
    parity_df = at.session_state["_ms_parity_result"]
    assert parity_df is not None
    assert len(parity_df) == 5
    assert (parity_df["Status"] == "PASS").all()
    assert (parity_df["TestA_Max_Abs_Diff"] == 0.0).all()
    assert (parity_df["TestB_Max_Abs_Diff"] == 0.0).all()
    assert any("Parity Audit PASS" in m.value for m in at.markdown)

    # Toggle Dark -> Light -> Dark cleanly with zero exceptions
    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    at.sidebar.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"
