"""Governance, SHA-256 integrity verification, manifest inspection, and read-only parity audit service."""

from __future__ import annotations

import copy
import importlib.metadata
import platform
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.app_core.config import (
    CANONICAL_FEATURES,
    CP10_MANIFEST_PATH,
    CP10_MODELS_DIR,
    CP10_TESTA_PREDS_PATH,
    CP10_TESTB_PREDS_PATH,
    FEATURE_SPECS,
    MODEL_SPECS,
    PROJECT_ROOT,
    VALIDATED_BENCHMARK_DATASETS,
)
from src.app_core.registry import ArtifactIntegrityError, ModelRegistry, compute_file_sha256

from .dataset_service import load_registered_benchmark
from .scoring_service import get_inference_service, get_model_registry

# Grounded architectural family descriptions matching src/app_core/registry.py concrete adapters
_MODEL_FAMILY_MAP: Dict[str, str] = {
    "s_learner": "Single-Model Meta-Learner (LGBMClassifier, 11 features incl. treatment)",
    "t_learner": "Two-Model Meta-Learner (2× LGBMClassifier: control & treatment arms)",
    "x_learner": "Two-Stage Imputed-Effect Meta-Learner (2× LGBMRegressor + 5× Propensity LGBMClassifier)",
    "dr_learner": "Doubly Robust AIPW Pseudo-Outcome Regressor (LGBMRegressor)",
    "propensity_or_logit_boost": "Experimental Propensity-Centred Causal Boosting (PropensityAwareORLogitBoost)",
}


def _safe_relative_path(path: Path) -> str:
    """Return a repository-relative POSIX path without exposing host absolute directories."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return path.name


def _sanitize_error_message(message: str) -> str:
    """Strip host-specific absolute PROJECT_ROOT prefixes from error strings before UI display."""
    root_str = str(PROJECT_ROOT.resolve())
    sanitized = message.replace(root_str + "\\", "").replace(root_str + "/", "").replace(root_str, "<repo>")
    sanitized = sanitized.replace("\\", "/")
    return sanitized


def get_application_version() -> str:
    """Return installed package version from pyproject.toml metadata, or 'Unavailable' if absent."""
    try:
        return importlib.metadata.version("telecom-uplift-modelling")
    except importlib.metadata.PackageNotFoundError:
        return "Unavailable"


def get_frozen_manifest(registry: Optional[ModelRegistry] = None) -> Dict[str, Any]:
    """Return a defensive deep copy of the frozen Checkpoint 10 manifest."""
    reg = registry if registry is not None else get_model_registry()
    return copy.deepcopy(reg.manifest)


def get_model_integrity_table(registry: Optional[ModelRegistry] = None) -> pd.DataFrame:
    """Verify SHA-256 digests of all 5 frozen CP10 model artifacts against the frozen manifest.

    Uses only safe relative paths and explicitly separates Expected vs Actual SHA-256 digests.
    A missing or mismatched artifact is always reported as Status='FAIL' / Verification_State='Failed'.
    """
    reg = registry if registry is not None else get_model_registry()
    try:
        expected_map = reg.manifest.get("model_file_sha256", {})
        manifest_ok = True
        manifest_err = ""
    except ArtifactIntegrityError as exc:
        expected_map = {}
        manifest_ok = False
        manifest_err = _sanitize_error_message(str(exc))

    rows = []
    for mid, spec in MODEL_SPECS.items():
        fpath = reg.models_dir / spec.filename
        rel_path = _safe_relative_path(fpath)
        expected_sha = str(expected_map.get(spec.filename, "")) if manifest_ok else ""
        actual_sha = compute_file_sha256(fpath) if fpath.is_file() else ""

        if not manifest_ok:
            status = "FAIL"
            v_state = "Failed"
            detail = manifest_err
        else:
            try:
                verified_sha = reg.verify_artifact_hash(mid)
                actual_sha = verified_sha
                status = "PASS"
                v_state = "Verified"
                detail = "Actual SHA-256 matches frozen manifest"
            except ArtifactIntegrityError as exc:
                status = "FAIL"
                v_state = "Failed"
                detail = _sanitize_error_message(str(exc))

        rows.append({
            "model_id": mid,
            "Model": spec.display_name,
            "Model_Family": _MODEL_FAMILY_MAP.get(mid, "Registered CP10 Learner"),
            "Artifact_Origin": "Frozen CP10 Research Artifact",
            "Artifact": spec.filename,
            "Relative_Path": rel_path,
            "Selected_Rounds": spec.selected_rounds,
            "Uplift_Scoring": True,
            "Potential_Proba": spec.supports_potential_proba,
            "Propensity": spec.supports_propensity,
            "Status": status,
            "Verification_State": v_state,
            "Expected_SHA256_Prefix": f"{expected_sha[:16]}..." if expected_sha else "UNAVAILABLE",
            "Actual_SHA256_Prefix": f"{actual_sha[:16]}..." if actual_sha else "MISSING",
            "Expected_SHA256": expected_sha,
            "Actual_SHA256": actual_sha,
            "SHA256_Prefix": f"{actual_sha[:16]}..." if (status == "PASS" and actual_sha) else "MISSING/MISMATCH",
            "SHA256_Full": actual_sha if status == "PASS" else "",
            "Detail": detail,
            "Theoretical_Notes": spec.theoretical_notes,
        })
    return pd.DataFrame(rows)


def get_benchmark_integrity_table(
    benchmark_registry: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> pd.DataFrame:
    """Verify existence and SHA-256 digests of registered synthetic benchmark datasets."""
    reg_map = benchmark_registry if benchmark_registry is not None else VALIDATED_BENCHMARK_DATASETS
    rows = []
    for bid, meta in reg_map.items():
        fpath = Path(meta["path"])
        rel_path = _safe_relative_path(fpath)
        expected = str(meta.get("dataset_sha256", ""))
        if not fpath.is_file():
            status, v_state, actual, detail = "FAIL", "Failed", "", f"Missing benchmark file: {rel_path}"
        else:
            actual = compute_file_sha256(fpath)
            if expected and actual == expected:
                status, v_state, detail = "PASS", "Verified", "Actual SHA-256 matches registered benchmark digest"
            else:
                status, v_state = "FAIL", "Failed"
                detail = f"SHA-256 mismatch (expected {expected[:16]}..., got {actual[:16]}...)"
        rows.append({
            "benchmark_id": bid,
            "Label": str(meta["label"]),
            "Relative_Path": rel_path,
            "Untouched_Holdout": bool(meta.get("is_untouched_holdout", False)),
            "Status": status,
            "Verification_State": v_state,
            "Expected_SHA256_Prefix": f"{expected[:16]}..." if expected else "UNAVAILABLE",
            "Actual_SHA256_Prefix": f"{actual[:16]}..." if actual else "MISSING",
            "Expected_SHA256": expected,
            "Actual_SHA256": actual,
            "SHA256_Prefix": f"{actual[:16]}..." if (status == "PASS" and actual) else "MISSING/MISMATCH",
            "SHA256_Full": actual if status == "PASS" else "",
            "Detail": detail,
        })
    return pd.DataFrame(rows)


def run_parity_audit() -> pd.DataFrame:
    """Run read-only Test A & Test B prediction parity audit against persisted CP10 predictions."""
    svc = get_inference_service()
    _, ds_a, _, _ = load_registered_benchmark("cp9_paired_testA")
    _, ds_b, _, _ = load_registered_benchmark("cp10_fresh_holdout_testB")
    saved_a = pd.read_parquet(CP10_TESTA_PREDS_PATH)
    saved_b = pd.read_parquet(CP10_TESTB_PREDS_PATH)

    batch_a = svc.score(ds_a, model_ids=None)
    batch_b = svc.score(ds_b, model_ids=None)

    ids_match_a = bool(np.array_equal(batch_a.predictions_df["customer_id"].to_numpy(), saved_a["customer_id"].to_numpy()))
    ids_match_b = bool(np.array_equal(batch_b.predictions_df["customer_id"].to_numpy(), saved_b["customer_id"].to_numpy()))

    rows = []
    for mid, spec in MODEL_SPECS.items():
        diff_a = float(
            np.max(np.abs(batch_a.predictions_df[spec.prediction_col].to_numpy() - saved_a[spec.prediction_col].to_numpy()))
        )
        diff_b = float(
            np.max(np.abs(batch_b.predictions_df[spec.prediction_col].to_numpy() - saved_b[spec.prediction_col].to_numpy()))
        )
        ok = ids_match_a and ids_match_b and diff_a == 0.0 and diff_b == 0.0
        rows.append({
            "Model": spec.display_name,
            "TestA_Max_Abs_Diff": diff_a,
            "TestB_Max_Abs_Diff": diff_b,
            "Row_Alignment": "EXACT" if (ids_match_a and ids_match_b) else "MISMATCH",
            "Status": "PASS" if ok else "FAIL",
        })
    return pd.DataFrame(rows)


def get_runtime_environment_table(packages: Optional[List[str]] = None) -> pd.DataFrame:
    """Return read-only runtime version diagnostics for pinned dependencies (no secrets or env vars)."""
    pkg_list = packages if packages is not None else [
        "streamlit",
        "plotly",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "pyarrow",
        "scikit-uplift",
    ]
    rows = [
        {"Component": "telecom-uplift-modelling (app)", "Version": get_application_version()},
        {"Component": "python", "Version": platform.python_version()},
    ]
    for pkg in pkg_list:
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "Unavailable"
        rows.append({"Component": pkg, "Version": ver})
    df = pd.DataFrame(rows)
    # Preserve legacy 'Package' alias column alongside 'Component' for existing callers/tests
    df["Package"] = df["Component"]
    return df


def get_feature_schema_table() -> pd.DataFrame:
    """Build the authoritative 10-feature schema contract directly from src.app_core.config.FEATURE_SPECS."""
    rows = []
    for idx, col in enumerate(CANONICAL_FEATURES, start=1):
        sp = FEATURE_SPECS[col]
        if sp.kind == "binary":
            allowed = "{0, 1}"
            rules = "Required; binary 0/1 (bool coerced to 0/1); finite; no nulls"
        elif sp.kind == "integer":
            hi_txt = f"{sp.domain_max:g}" if sp.domain_max is not None else "∞"
            allowed = f"[{sp.domain_min:g}, {hi_txt}] (integer)"
            rules = "Required; exact integer (no decimals or bools); finite; no nulls"
        else:
            hi_txt = f"{sp.domain_max:g}" if sp.domain_max is not None else "∞"
            allowed = f"[{sp.domain_min:g}, {hi_txt}]"
            rules = "Required; numeric float (no bools); finite; no nulls"

        rows.append({
            "Order": idx,
            "Feature": sp.name,
            "Expected_Type": sp.kind,
            "Required": True,
            "Allowed_Domain": allowed,
            "CP9_Train_Range": f"[{sp.train_min:.4g}, {sp.train_max:.4g}]",
            "CP9_Train_Mean": round(sp.train_mean, 4),
            "CP9_Train_SD": round(sp.train_std, 4),
            "Validation_Rules": rules,
        })
    return pd.DataFrame(rows)


def get_inference_pipeline_stages() -> List[Dict[str, str]]:
    """Return the exact 8-stage local batch inference lifecycle implemented in src/app_core/."""
    return [
        {
            "stage": "1",
            "name": "Dataset Input",
            "module": "app/services/dataset_service.py",
            "detail": "Uploaded CSV/Parquet (Production or Observational) or SHA-256-verified registered synthetic benchmark (defensive copy).",
        },
        {
            "stage": "2",
            "name": "Schema & OOD Validation",
            "module": "src/app_core/validation.py",
            "detail": "Hard errors reject missing features, NaN/Inf, invalid types, and domain violations; soft OOD warnings retain valid rows.",
        },
        {
            "stage": "3",
            "name": "Canonical Preprocessing",
            "module": "src/app_core/preprocessing.py",
            "detail": "Enforces exact 10-feature training column order and int64/float64 dtypes with zero external scaling or PCA.",
        },
        {
            "stage": "4",
            "name": "Verified Model Loading",
            "module": "src/app_core/registry.py",
            "detail": "Verifies SHA-256 against checkpoint10_frozen_manifest.json before joblib deserialization and adapter validation.",
        },
        {
            "stage": "5",
            "name": "Counterfactual / Stage-2 Prediction",
            "module": "src/app_core/registry.py",
            "detail": "Runs model-native inference: counterfactual (T=1/T=0) for S/T/Prop-OR, imputed tau0/tau1 + propensity for X, AIPW regressor for DR.",
        },
        {
            "stage": "6",
            "name": "Uplift & Output Integrity Check",
            "module": "src/app_core/inference.py",
            "detail": "Produces predicted uplift (p1 - p0 or direct ITE) and validates shape, finiteness, uplift in [-1, 1], and probabilities in [0, 1].",
        },
        {
            "stage": "7",
            "name": "Deterministic Ranking & Deciles",
            "module": "src/app_core/ranking.py",
            "detail": "Ranks customers by (-predicted_uplift, original_row_index), assigns deciles (D10–D1) and positive/neutral/negative segments.",
        },
        {
            "stage": "8",
            "name": "Policy Simulation (When Requested)",
            "module": "src/app_core/policy.py",
            "detail": "Simulates model-estimated incremental conversions, revenue, cost, net return, and ROI under user-supplied unit economics.",
        },
    ]


def build_system_health_table(
    state: Mapping[str, Any],
    model_integrity_df: pd.DataFrame,
    benchmark_integrity_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build structured system & session diagnostics explicitly distinguishing Verified / Available / Not loaded / Not applicable / Failed."""
    n_mod = len(model_integrity_df)
    n_mod_pass = int((model_integrity_df["Status"] == "PASS").sum()) if n_mod else 0
    mod_state = "Verified" if (n_mod > 0 and n_mod_pass == n_mod) else "Failed"

    n_bench = len(benchmark_integrity_df)
    n_bench_pass = int((benchmark_integrity_df["Status"] == "PASS").sum()) if n_bench else 0
    bench_state = "Verified" if (n_bench > 0 and n_bench_pass == n_bench) else "Failed"

    validated = state.get("active_validated_dataset")
    report = state.get("active_validation_report")
    active_label = str(state.get("active_dataset_label", "No dataset loaded"))
    active_source = state.get("active_dataset_source")

    if validated is not None and report is not None:
        if validated.is_registry_verified_benchmark:
            ds_state = "Verified"
            ds_detail = f"{active_label} (registered synthetic benchmark)"
        else:
            ds_state = "Available"
            ds_detail = f"{active_label} ({active_source or 'uploaded_file'} · {report.mode.value})"
        shape_state = "Available"
        shape_detail = f"{report.n_rows:,} rows × {len(CANONICAL_FEATURES)} canonical features ({report.n_ood_rows:,} OOD-range)"
    elif report is not None and not report.is_valid:
        ds_state = "Failed"
        ds_detail = f"{active_label} ({len(report.errors)} validation error(s))"
        shape_state = "Not applicable"
        shape_detail = "Resolve validation errors to activate dataset"
    else:
        ds_state = "Not loaded"
        ds_detail = "No active dataset loaded in current session"
        shape_state = "Not applicable"
        shape_detail = "Load a dataset to inspect row and feature dimensions"

    primary_id = str(state.get("primary_model_id", ""))
    selected_ids = list(state.get("selected_model_ids", []))
    primary_name = MODEL_SPECS[primary_id].display_name if primary_id in MODEL_SPECS else "Unavailable"
    sel_names = ", ".join(MODEL_SPECS[m].display_name for m in selected_ids if m in MODEL_SPECS) or "None"

    scored_batch = state.get("scored_batch")
    if scored_batch is not None and hasattr(scored_batch, "results"):
        scoring_state = "Available"
        scored_names = ", ".join(MODEL_SPECS[m].display_name for m in scored_batch.results if m in MODEL_SPECS)
        total_ms = sum(float(v) for v in scored_batch.inference_seconds.values()) * 1000.0
        scoring_detail = f"{len(scored_batch.results)} model(s) scored ({scored_names})"
        duration_state = "Available"
        duration_detail = f"{total_ms:.1f} ms total across {len(scored_batch.predictions_df):,} rows"
    else:
        scoring_state = "Not loaded"
        scoring_detail = "No scoring run recorded for active dataset"
        duration_state = "Not applicable"
        duration_detail = "Run scoring in Model Lab or Campaign Simulator to record latency"

    theme_mode = str(state.get("theme_mode", "dark")).lower()
    app_ver = get_application_version()

    rows = [
        {
            "Check": "Model Registry & Artifact SHA-256",
            "State": mod_state,
            "Detail": f"{n_mod_pass}/{n_mod} frozen CP10 model artifacts match manifest",
        },
        {
            "Check": "Registered Synthetic Benchmarks SHA-256",
            "State": bench_state,
            "Detail": f"{n_bench_pass}/{n_bench} registered benchmark files match registry digests",
        },
        {
            "Check": "Active Dataset & Source",
            "State": ds_state,
            "Detail": ds_detail,
        },
        {
            "Check": "Active Dataset Dimensions",
            "State": shape_state,
            "Detail": shape_detail,
        },
        {
            "Check": "Active Model Selection",
            "State": "Available" if primary_id in MODEL_SPECS else "Not applicable",
            "Detail": f"Primary: {primary_name} · Selected: {sel_names}",
        },
        {
            "Check": "Latest Scoring Status",
            "State": scoring_state,
            "Detail": scoring_detail,
        },
        {
            "Check": "Latest Scoring Duration",
            "State": duration_state,
            "Detail": duration_detail,
        },
        {
            "Check": "Application & Python Runtime",
            "State": "Available" if app_ver != "Unavailable" else "Not applicable",
            "Detail": f"telecom-uplift-modelling {app_ver} · Python {platform.python_version()} · Local batch Streamlit runtime",
        },
        {
            "Check": "Active Appearance Theme",
            "State": "Available",
            "Detail": f"{theme_mode.capitalize()} mode (dual-theme token contract active)",
        },
    ]
    return pd.DataFrame(rows)


def get_architecture_layers() -> pd.DataFrame:
    """Return accurate 6-layer local application architecture documentation (no invented infrastructure)."""
    return pd.DataFrame(
        [
            {
                "Layer": "1. Streamlit UI (app/views/, app/components/, app/theme/)",
                "Responsibility": "Interactive presentation, Dual Dark/Light token styling, Plotly visualizations, and epistemic disclosures. Contains zero ML or causal math.",
            },
            {
                "Layer": "2. Application Services & State (app/services/, app/state/)",
                "Responsibility": "Thin orchestration, @st.cache_resource immutable benchmark cloning, typed session state, and atomic stale-result invalidation.",
            },
            {
                "Layer": "3. Authoritative ML Backend (src/app_core/)",
                "Responsibility": "Streamlit-free production library for schema/OOD validation, canonical preprocessing, SHA-256 registry, inference, ranking, policy, and evaluation.",
            },
            {
                "Layer": "4. Model Registry & Frozen CP10 Artifacts",
                "Responsibility": f"Five frozen Checkpoint 10 joblib artifacts verified against {_safe_relative_path(CP10_MANIFEST_PATH)} in {_safe_relative_path(CP10_MODELS_DIR)}.",
            },
            {
                "Layer": "5. Local Benchmark & Upload Storage",
                "Responsibility": "Read-only local Parquet files for registered synthetic benchmarks (CP9 Test A, CP10 Test B) plus in-memory uploaded CSV/Parquet parsing (no database).",
            },
            {
                "Layer": "6. Causal Evaluation Layer (src/app_core/evaluation.py + src/evaluation/causal_selection.py)",
                "Responsibility": "Strictly separated ground-truth benchmark evaluation (sealed provenance token) vs cross-fitted observational causal audit (R-Loss, IPW-Qini, DR criteria).",
            },
        ]
    )
