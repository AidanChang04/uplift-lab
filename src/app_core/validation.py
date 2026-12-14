"""Schema, domain, operating-mode, and soft OOD validation for telecom uplift datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_FEATURES,
    CUSTOMER_ID_COL,
    FEATURE_SPECS,
    GROUND_TRUTH_COLS,
    OBSERVATIONAL_COLS,
    OPTIONAL_TRUE_PROPENSITY_COL,
    OperatingMode,
    VALIDATED_BENCHMARK_DATASETS,
)


# Module-private runtime sentinel that cannot be forged by external callers
_PROVENANCE_SEAL: object = object()


class UntrustedBenchmarkError(ValueError):
    """Raised when ground-truth evaluation is requested without trusted benchmark provenance."""


@dataclass(frozen=True)
class _BenchmarkProvenance:
    """Internal sealed provenance token for ground-truth evaluation.

    Issued exclusively by `load_validated_benchmark()` (for SHA-256-verified registered
    benchmarks) or by the non-public `_build_synthetic_ground_truth_fixture()` test helper.
    """

    benchmark_id: str
    source: str  # "registered_benchmark" | "synthetic_test_fixture"
    dataset_sha256: Optional[str]
    n_rows: int
    gt_digest: str
    _seal: object = field(repr=False, compare=False)


def _compute_gt_digest(gt_df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 digest over validated ground-truth potential-outcome arrays."""
    h = hashlib.sha256()
    for col in GROUND_TRUTH_COLS:
        arr = np.ascontiguousarray(gt_df[col].to_numpy(dtype=np.float64))
        h.update(col.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ValidationIssue:
    """Structured error or warning entry with optional sample failing row indices."""

    code: str
    severity: str  # "error", "warning", "info"
    column: Optional[str]
    message: str
    affected_rows: int = 0
    sample_row_indices: Tuple[int, ...] = ()


@dataclass
class ValidationReport:
    """Full structured output of dataset validation and OOD screening."""

    mode: OperatingMode
    is_valid: bool
    n_rows: int
    errors: List[ValidationIssue] = field(default_factory=list)
    ood_warnings: List[ValidationIssue] = field(default_factory=list)
    info_notes: List[ValidationIssue] = field(default_factory=list)
    ood_row_mask: Optional[np.ndarray] = None
    ood_feature_summary: Optional[pd.DataFrame] = None

    @property
    def n_ood_rows(self) -> int:
        if self.ood_row_mask is None:
            return 0
        return int(np.sum(self.ood_row_mask))


@dataclass
class ValidatedDataset:
    """Validated, separated dataset container ready for canonical preprocessing and serving."""

    mode: OperatingMode
    features_raw: pd.DataFrame
    customer_ids: pd.Series
    has_original_customer_id: bool
    observational_cols: Optional[pd.DataFrame]
    ground_truth_cols: Optional[pd.DataFrame]
    true_propensity: Optional[np.ndarray]
    report: ValidationReport
    benchmark_id: Optional[str] = None
    _benchmark_provenance: Optional[_BenchmarkProvenance] = field(default=None, repr=False, compare=False)

    @property
    def is_registry_verified_benchmark(self) -> bool:
        """True iff this dataset carries an intact, SHA-256-verified registered benchmark token."""
        try:
            verify_ground_truth_provenance(self, allow_test_fixture=False)
            return True
        except UntrustedBenchmarkError:
            return False


def _sample_idx(mask: np.ndarray, limit: int = 15) -> Tuple[int, ...]:
    idx = np.flatnonzero(mask)
    return tuple(int(i) for i in idx[:limit])


def validate_dataset(
    df: pd.DataFrame,
    mode: OperatingMode = OperatingMode.PRODUCTION_SCORING,
    is_validated_benchmark: bool = False,
    batch_shift_z_threshold: float = 0.50,
    extreme_z_threshold: float = 4.0,
) -> Tuple[ValidationReport, Optional[ValidatedDataset]]:
    """Validate an input DataFrame against an explicitly chosen OperatingMode.

    Hard errors reject invalid schemas, missing/infinite values, and domain violations.
    Soft OOD checks (observed training range AND distributional tail/mean shift) emit
    warnings without rejecting otherwise valid customers.
    """
    if not isinstance(df, pd.DataFrame):
        rep = ValidationReport(
            mode=mode, is_valid=False, n_rows=0,
            errors=[ValidationIssue("INVALID_TYPE", "error", None, f"Expected pandas DataFrame, got {type(df).__name__}.")],
        )
        return rep, None

    n_rows = len(df)
    errors: List[ValidationIssue] = []
    ood_warnings: List[ValidationIssue] = []
    info_notes: List[ValidationIssue] = []

    if n_rows == 0:
        errors.append(ValidationIssue("EMPTY_DATASET", "error", None, "Input dataset contains 0 rows."))

    # Check duplicate column names
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].unique().tolist()
        errors.append(ValidationIssue("DUPLICATE_COLUMNS", "error", None, f"Duplicate column names detected: {dups}."))

    # Guard against unvalidated ground-truth benchmark requests
    if mode == OperatingMode.GROUND_TRUTH_BENCHMARK and not is_validated_benchmark:
        errors.append(
            ValidationIssue(
                "UNVALIDATED_BENCHMARK",
                "error",
                None,
                "Ground-truth benchmark mode requires a registry-verified benchmark dataset loaded via "
                "load_validated_benchmark(benchmark_id). Never assume uploaded columns named 'true_uplift', "
                "'p_control', or 'p_treatment' represent genuine counterfactual ground truth.",
            )
        )
    elif mode == OperatingMode.GROUND_TRUTH_BENCHMARK and is_validated_benchmark:
        info_notes.append(
            ValidationIssue(
                "UNVERIFIED_BENCHMARK_PROVENANCE",
                "info",
                None,
                "Caller-supplied is_validated_benchmark=True checks schema consistency only and does NOT "
                "issue trusted benchmark provenance for evaluate_ground_truth(); use load_validated_benchmark().",
            )
        )

    # Check required feature columns
    missing_feats = [c for c in CANONICAL_FEATURES if c not in df.columns]
    if missing_feats:
        errors.append(
            ValidationIssue(
                "MISSING_FEATURES", "error", None,
                f"Missing required customer feature column(s): {missing_feats}.",
            )
        )

    # Mode-specific required columns
    if mode == OperatingMode.OBSERVATIONAL_AUDIT:
        missing_obs = [c for c in OBSERVATIONAL_COLS if c not in df.columns]
        if missing_obs:
            errors.append(
                ValidationIssue(
                    "MISSING_OBSERVATIONAL_COLS", "error", None,
                    f"Observational audit mode requires columns {list(OBSERVATIONAL_COLS)}; missing: {missing_obs}.",
                )
            )
    elif mode == OperatingMode.GROUND_TRUTH_BENCHMARK:
        missing_gt = [c for c in GROUND_TRUTH_COLS if c not in df.columns]
        if missing_gt:
            errors.append(
                ValidationIssue(
                    "MISSING_GROUND_TRUTH_COLS", "error", None,
                    f"Ground-truth benchmark mode requires columns {list(GROUND_TRUTH_COLS)}; missing: {missing_gt}.",
                )
            )

    # Note unexpected extra columns explicitly (retained as info without rejecting valid CRM exports)
    known_cols = (
        set(CANONICAL_FEATURES)
        | {CUSTOMER_ID_COL, OPTIONAL_TRUE_PROPENSITY_COL, "split"}
        | set(OBSERVATIONAL_COLS)
        | set(GROUND_TRUTH_COLS)
    )
    extra_cols = [c for c in df.columns if c not in known_cols]
    if extra_cols:
        info_notes.append(
            ValidationIssue(
                "EXTRA_COLUMNS_IGNORED", "info", None,
                f"Ignoring {len(extra_cols)} unexpected extra column(s) not used by the frozen models: {extra_cols}.",
            )
        )

    # Note if ground-truth-like columns appear in production mode (intentionally ignored)
    if mode == OperatingMode.PRODUCTION_SCORING:
        present_gt = [c for c in GROUND_TRUTH_COLS if c in df.columns]
        if present_gt:
            info_notes.append(
                ValidationIssue(
                    "GROUND_TRUTH_IGNORED_IN_PROD", "info", None,
                    f"Columns {present_gt} are present but ignored in Production Scoring mode. "
                    "Select Ground-Truth Benchmark mode with a validated benchmark dataset to evaluate against ground truth.",
                )
            )

    if errors:
        return ValidationReport(mode=mode, is_valid=False, n_rows=n_rows, errors=errors, info_notes=info_notes), None

    # Validate & coerce each canonical feature column
    coerced_cols: Dict[str, np.ndarray] = {}
    for col in CANONICAL_FEATURES:
        spec = FEATURE_SPECS[col]
        raw_series = df[col]
        # Reject booleans masquerading as continuous/integer features; allow bool -> 0/1 for binary features
        if pd.api.types.is_bool_dtype(raw_series):
            if spec.kind != "binary":
                errors.append(
                    ValidationIssue(
                        "NON_NUMERIC_VALUE", "error", col,
                        f"Column '{col}' expects {spec.kind} numeric values, got boolean dtype.",
                        affected_rows=n_rows, sample_row_indices=tuple(range(min(n_rows, 15))),
                    )
                )
                continue
            num_series = raw_series.astype(np.float64)
        else:
            num_series = pd.to_numeric(raw_series, errors="coerce")

        # Distinguish originally missing vs unparseable non-numeric strings
        orig_na = raw_series.isna().to_numpy()
        coerced_na = num_series.isna().to_numpy()
        parse_fail = coerced_na & (~orig_na)
        if parse_fail.any():
            errors.append(
                ValidationIssue(
                    "NON_NUMERIC_VALUE", "error", col,
                    f"Column '{col}' contains {int(parse_fail.sum())} non-numeric value(s).",
                    affected_rows=int(parse_fail.sum()), sample_row_indices=_sample_idx(parse_fail),
                )
            )
            continue

        if orig_na.any():
            errors.append(
                ValidationIssue(
                    "MISSING_VALUE", "error", col,
                    f"Column '{col}' contains {int(orig_na.sum())} missing (NaN/null) value(s).",
                    affected_rows=int(orig_na.sum()), sample_row_indices=_sample_idx(orig_na),
                )
            )
            continue

        arr = num_series.to_numpy(dtype=np.float64)
        inf_mask = ~np.isfinite(arr)
        if inf_mask.any():
            errors.append(
                ValidationIssue(
                    "INFINITE_VALUE", "error", col,
                    f"Column '{col}' contains {int(inf_mask.sum())} infinite (+/-Inf) value(s).",
                    affected_rows=int(inf_mask.sum()), sample_row_indices=_sample_idx(inf_mask),
                )
            )
            continue

        # Domain checks (hard errors)
        if spec.kind == "binary":
            bad_bin = ~np.isin(arr, [0.0, 1.0])
            if bad_bin.any():
                errors.append(
                    ValidationIssue(
                        "INVALID_BINARY_DOMAIN", "error", col,
                        f"Binary column '{col}' must contain only 0 or 1 ({int(bad_bin.sum())} invalid row(s)).",
                        affected_rows=int(bad_bin.sum()), sample_row_indices=_sample_idx(bad_bin),
                    )
                )
                continue
        elif spec.kind == "integer":
            bad_int = (arr != np.floor(arr))
            if bad_int.any():
                errors.append(
                    ValidationIssue(
                        "NON_INTEGER_VALUE", "error", col,
                        f"Integer column '{col}' contains {int(bad_int.sum())} non-integer value(s).",
                        affected_rows=int(bad_int.sum()), sample_row_indices=_sample_idx(bad_int),
                    )
                )
                continue

        if spec.domain_min is not None:
            below_dom = arr < spec.domain_min
            if below_dom.any():
                errors.append(
                    ValidationIssue(
                        "BELOW_DOMAIN_MIN", "error", col,
                        f"Column '{col}' has {int(below_dom.sum())} value(s) below valid domain minimum {spec.domain_min}.",
                        affected_rows=int(below_dom.sum()), sample_row_indices=_sample_idx(below_dom),
                    )
                )
                continue
        if spec.domain_max is not None:
            above_dom = arr > spec.domain_max
            if above_dom.any():
                errors.append(
                    ValidationIssue(
                        "ABOVE_DOMAIN_MAX", "error", col,
                        f"Column '{col}' has {int(above_dom.sum())} value(s) above valid domain maximum {spec.domain_max}.",
                        affected_rows=int(above_dom.sum()), sample_row_indices=_sample_idx(above_dom),
                    )
                )
                continue

        coerced_cols[col] = arr.astype(np.int64) if spec.kind in ("binary", "integer") else arr

    # Validate observational columns if required or present in benchmark mode
    obs_df: Optional[pd.DataFrame] = None
    if all(c in df.columns for c in OBSERVATIONAL_COLS):
        obs_parsed: Dict[str, np.ndarray] = {}
        obs_ok = True
        for col in OBSERVATIONAL_COLS:
            ns = pd.to_numeric(df[col], errors="coerce")
            bad = ns.isna().to_numpy() | (~np.isfinite(ns.fillna(0.0).to_numpy())) | (~np.isin(ns.fillna(-1.0).to_numpy(), [0.0, 1.0]))
            if bad.any():
                if mode == OperatingMode.OBSERVATIONAL_AUDIT:
                    errors.append(
                        ValidationIssue(
                            "INVALID_OBSERVATIONAL_VALUE", "error", col,
                            f"Observational column '{col}' must be binary 0/1 with no missing values ({int(bad.sum())} invalid row(s)).",
                            affected_rows=int(bad.sum()), sample_row_indices=_sample_idx(bad),
                        )
                    )
                obs_ok = False
            else:
                obs_parsed[col] = ns.to_numpy(dtype=np.int64)
        if obs_ok:
            if mode == OperatingMode.OBSERVATIONAL_AUDIT and len(np.unique(obs_parsed["treatment"])) < 2:
                errors.append(
                    ValidationIssue(
                        "SINGLE_TREATMENT_ARM", "error", "treatment",
                        "Observational audit requires both treated (1) and control (0) customers.",
                    )
                )
            else:
                obs_df = pd.DataFrame(obs_parsed, index=range(n_rows))

    # Validate ground-truth columns ONLY in validated benchmark mode
    gt_df: Optional[pd.DataFrame] = None
    true_prop_arr: Optional[np.ndarray] = None
    if mode == OperatingMode.GROUND_TRUTH_BENCHMARK:
        gt_parsed: Dict[str, np.ndarray] = {}
        for col in GROUND_TRUTH_COLS:
            ns = pd.to_numeric(df[col], errors="coerce")
            bad = ns.isna().to_numpy() | (~np.isfinite(ns.fillna(0.0).to_numpy()))
            if bad.any():
                errors.append(
                    ValidationIssue(
                        "INVALID_GROUND_TRUTH_VALUE", "error", col,
                        f"Ground-truth column '{col}' contains {int(bad.sum())} missing/non-finite value(s).",
                        affected_rows=int(bad.sum()), sample_row_indices=_sample_idx(bad),
                    )
                )
            else:
                arr = ns.to_numpy(dtype=np.float64)
                if col in ("p_control", "p_treatment") and ((arr < 0.0).any() or (arr > 1.0).any()):
                    oob = (arr < 0.0) | (arr > 1.0)
                    errors.append(
                        ValidationIssue(
                            "INVALID_PROBABILITY_BOUNDS", "error", col,
                            f"Probability column '{col}' must lie in [0, 1] ({int(oob.sum())} invalid row(s)).",
                            affected_rows=int(oob.sum()), sample_row_indices=_sample_idx(oob),
                        )
                    )
                else:
                    gt_parsed[col] = arr
        if len(gt_parsed) == len(GROUND_TRUTH_COLS):
            consistency_err = np.abs((gt_parsed["p_treatment"] - gt_parsed["p_control"]) - gt_parsed["true_uplift"])
            bad_cons = consistency_err > 1e-6
            if bad_cons.any():
                errors.append(
                    ValidationIssue(
                        "INCONSISTENT_GROUND_TRUTH", "error", "true_uplift",
                        f"true_uplift does not equal (p_treatment - p_control) within 1e-6 on {int(bad_cons.sum())} row(s).",
                        affected_rows=int(bad_cons.sum()), sample_row_indices=_sample_idx(bad_cons),
                    )
                )
            else:
                gt_df = pd.DataFrame(gt_parsed, index=range(n_rows))

        if OPTIONAL_TRUE_PROPENSITY_COL in df.columns:
            ps = pd.to_numeric(df[OPTIONAL_TRUE_PROPENSITY_COL], errors="coerce")
            if not ps.isna().any() and np.isfinite(ps).all() and (ps > 0.0).all() and (ps < 1.0).all():
                true_prop_arr = ps.to_numpy(dtype=np.float64)

    if errors:
        return ValidationReport(mode=mode, is_valid=False, n_rows=n_rows, errors=errors, info_notes=info_notes), None

    # Preserve customer_id separately if provided
    if CUSTOMER_ID_COL in df.columns:
        cid_series = df[CUSTOMER_ID_COL].reset_index(drop=True)
        has_orig_cid = True
        if cid_series.isna().any():
            info_notes.append(
                ValidationIssue("MISSING_CUSTOMER_ID", "info", CUSTOMER_ID_COL, "Some customer_id values are missing.")
            )
        if cid_series.duplicated().any():
            n_dup = int(cid_series.duplicated().sum())
            ood_warnings.append(
                ValidationIssue(
                    "DUPLICATE_CUSTOMER_ID", "warning", CUSTOMER_ID_COL,
                    f"Detected {n_dup} duplicate customer_id entries; row order will still be preserved.",
                    affected_rows=n_dup,
                )
            )
    else:
        cid_series = pd.Series(np.arange(n_rows, dtype=np.int64), name=CUSTOMER_ID_COL)
        has_orig_cid = False

    # === Soft OOD Detection (Observed Training Range AND Distributional Tail / Mean-Shift) ===
    # Never rejects valid rows!
    ood_row_mask = np.zeros(n_rows, dtype=bool)
    ood_summary_rows = []
    for col in CANONICAL_FEATURES:
        spec = FEATURE_SPECS[col]
        arr = coerced_cols[col].astype(np.float64)
        range_oob = (arr < spec.train_min) | (arr > spec.train_max)
        if spec.kind != "binary":
            z_scores = np.abs((arr - spec.train_mean) / spec.train_std) if spec.train_std > 0 else np.zeros_like(arr)
            extreme_z = z_scores > extreme_z_threshold
            tail_oob = (arr < spec.train_q01) | (arr > spec.train_q99)
        else:
            z_scores = np.zeros_like(arr)
            extreme_z = np.zeros(n_rows, dtype=bool)
            tail_oob = np.zeros(n_rows, dtype=bool)

        row_ood = range_oob
        ood_row_mask |= row_ood

        batch_mean_z = float(abs(arr.mean() - spec.train_mean) / spec.train_std) if spec.train_std > 0 else 0.0
        n_range_oob = int(range_oob.sum())
        n_extreme_z = int(extreme_z.sum())
        pct_extreme_z = float(100.0 * extreme_z.mean())
        pct_tail = float(100.0 * tail_oob.mean())

        if n_range_oob > 0:
            ood_warnings.append(
                ValidationIssue(
                    "OOD_RANGE_WARNING", "warning", col,
                    f"Feature '{col}' has {n_range_oob} row(s) outside observed CP9 training range "
                    f"[{spec.train_min:.2f}, {spec.train_max:.2f}] (observations retained for scoring).",
                    affected_rows=n_range_oob, sample_row_indices=_sample_idx(range_oob),
                )
            )
        # Emit extreme-z warning only when genuinely anomalous (avoids false alarms on right-skewed
        # Gamma/Poisson in-distribution tails where ~0.15%-0.35% of rows naturally exceed z=4 within range)
        if n_extreme_z > 0 and (
            n_rows < 30 or pct_extreme_z > 1.0 or bool((extreme_z & range_oob).any())
        ):
            ood_warnings.append(
                ValidationIssue(
                    "OOD_EXTREME_Z_WARNING", "warning", col,
                    f"Feature '{col}' has {n_extreme_z} row(s) ({pct_extreme_z:.2f}%) exceeding |z| > {extreme_z_threshold:.1f} "
                    "relative to the CP9 training distribution.",
                    affected_rows=n_extreme_z, sample_row_indices=_sample_idx(extreme_z),
                )
            )
        if n_rows >= 30 and batch_mean_z > batch_shift_z_threshold:
            ood_warnings.append(
                ValidationIssue(
                    "OOD_DISTRIBUTION_SHIFT_WARNING", "warning", col,
                    f"Feature '{col}' exhibits a batch mean shift of {batch_mean_z:.2f} training SDs "
                    f"(batch mean={arr.mean():.3f} vs train mean={spec.train_mean:.3f}).",
                    affected_rows=n_rows,
                )
            )
        elif n_rows >= 30 and spec.kind != "binary" and pct_tail > 5.0:
            ood_warnings.append(
                ValidationIssue(
                    "OOD_TAIL_CONCENTRATION_WARNING", "warning", col,
                    f"Feature '{col}' has {pct_tail:.1f}% of rows outside training [1%, 99%] quantiles "
                    "(expected ~2.0% under in-distribution data).",
                    affected_rows=int(tail_oob.sum()),
                )
            )

        ood_summary_rows.append({
            "Feature": col,
            "Batch_Min": float(arr.min()),
            "Batch_Mean": float(arr.mean()),
            "Batch_Max": float(arr.max()),
            "Train_Min": spec.train_min,
            "Train_Mean": spec.train_mean,
            "Train_Max": spec.train_max,
            "Rows_Outside_Train_Range": n_range_oob,
            "Rows_Extreme_Z": n_extreme_z,
            "Pct_Outside_Q01_Q99": pct_tail,
            "Batch_Mean_Shift_SD": batch_mean_z,
        })

    features_clean = pd.DataFrame({c: coerced_cols[c] for c in CANONICAL_FEATURES}, index=range(n_rows))
    report = ValidationReport(
        mode=mode,
        is_valid=True,
        n_rows=n_rows,
        errors=[],
        ood_warnings=ood_warnings,
        info_notes=info_notes,
        ood_row_mask=ood_row_mask,
        ood_feature_summary=pd.DataFrame(ood_summary_rows),
    )
    validated = ValidatedDataset(
        mode=mode,
        features_raw=features_clean,
        customer_ids=cid_series,
        has_original_customer_id=has_orig_cid,
        observational_cols=obs_df,
        ground_truth_cols=gt_df,
        true_propensity=true_prop_arr,
        report=report,
    )
    return report, validated


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_ground_truth_provenance(
    validated: ValidatedDataset,
    *,
    allow_test_fixture: bool = True,
) -> _BenchmarkProvenance:
    """Verify that a ValidatedDataset carries an intact, sealed ground-truth provenance token.

    Raises UntrustedBenchmarkError (subclass of ValueError) if the dataset is not in
    GROUND_TRUTH_BENCHMARK mode, lacks ground-truth columns, lacks a valid sealed token,
    was created merely via `is_validated_benchmark=True`, or had its provenance or
    ground-truth columns modified after verification.
    """
    if not isinstance(validated, ValidatedDataset):
        raise UntrustedBenchmarkError(
            "Ground-truth evaluation is restricted strictly to a ValidatedDataset loaded via "
            "load_validated_benchmark(benchmark_id)."
        )
    if validated.mode != OperatingMode.GROUND_TRUTH_BENCHMARK or validated.ground_truth_cols is None:
        raise UntrustedBenchmarkError(
            "Ground-truth evaluation (PEHE, MAE, Oracle policy value) is restricted strictly to "
            "OperatingMode.GROUND_TRUTH_BENCHMARK with a registry-verified benchmark loaded via "
            "load_validated_benchmark(benchmark_id)."
        )

    token = validated._benchmark_provenance
    if not isinstance(token, _BenchmarkProvenance) or token._seal is not _PROVENANCE_SEAL:
        raise UntrustedBenchmarkError(
            "Ground-truth evaluation is restricted strictly to registry-verified benchmark datasets "
            "loaded via load_validated_benchmark(benchmark_id). Passing is_validated_benchmark=True "
            "on an arbitrary DataFrame does not establish genuine counterfactual ground truth."
        )

    if token.source == "registered_benchmark":
        if token.benchmark_id not in VALIDATED_BENCHMARK_DATASETS:
            raise UntrustedBenchmarkError(
                f"Benchmark provenance references unknown benchmark_id '{token.benchmark_id}'."
            )
        expected_sha = VALIDATED_BENCHMARK_DATASETS[token.benchmark_id].get("dataset_sha256")
        if expected_sha is not None and token.dataset_sha256 != expected_sha:
            raise UntrustedBenchmarkError(
                f"Benchmark provenance SHA-256 mismatch for '{token.benchmark_id}'."
            )
        if validated.benchmark_id != token.benchmark_id:
            raise UntrustedBenchmarkError(
                f"Benchmark ID mismatch: dataset has '{validated.benchmark_id}' but token is for '{token.benchmark_id}'."
            )
    elif token.source == "synthetic_test_fixture":
        if not allow_test_fixture:
            raise UntrustedBenchmarkError(
                "Dataset is a synthetic test fixture, not a SHA-256-verified registered benchmark."
            )
        if not token.benchmark_id.startswith("test_fixture:") or validated.benchmark_id != token.benchmark_id:
            raise UntrustedBenchmarkError("Invalid synthetic test fixture provenance metadata.")
    else:
        raise UntrustedBenchmarkError(f"Unrecognized benchmark provenance source '{token.source}'.")

    gt_df = validated.ground_truth_cols
    if len(gt_df) != token.n_rows or _compute_gt_digest(gt_df) != token.gt_digest:
        raise UntrustedBenchmarkError(
            "Ground-truth columns were modified after provenance verification; refusing evaluation."
        )
    return token


def load_validated_benchmark(benchmark_id: str) -> Tuple[ValidationReport, ValidatedDataset]:
    """Load and SHA-256-verify a registered synthetic ground-truth benchmark dataset.

    This is the official entry point for trusted ground-truth evaluation. It verifies
    the registered dataset file's SHA-256 digest and attaches an internal sealed
    provenance token that `evaluate_ground_truth()` verifies before computing PEHE or
    Oracle policy metrics.
    """
    if benchmark_id not in VALIDATED_BENCHMARK_DATASETS:
        supported = ", ".join(VALIDATED_BENCHMARK_DATASETS.keys())
        raise KeyError(f"Unknown benchmark_id '{benchmark_id}'. Registered benchmarks: {supported}")

    meta = VALIDATED_BENCHMARK_DATASETS[benchmark_id]
    path = Path(meta["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Registered benchmark file not found: {path}")

    expected_sha = meta.get("dataset_sha256")
    actual_sha = _sha256_file(path)
    if expected_sha is not None and actual_sha != expected_sha:
        raise RuntimeError(
            f"Benchmark SHA-256 mismatch for '{benchmark_id}': expected {expected_sha}, got {actual_sha}."
        )

    df = pd.read_parquet(path)
    split_filter = meta.get("split_filter")
    if split_filter is not None:
        df = df[df["split"] == split_filter].reset_index(drop=True)

    report, validated = validate_dataset(
        df,
        mode=OperatingMode.GROUND_TRUTH_BENCHMARK,
        is_validated_benchmark=True,
    )
    if not report.is_valid or validated is None or validated.ground_truth_cols is None:
        msgs = "; ".join(f"[{e.code}] {e.message}" for e in report.errors)
        raise RuntimeError(f"Registered benchmark '{benchmark_id}' failed schema validation: {msgs}")

    # Replace the caller-flag info note with verified provenance note
    report.info_notes = [n for n in report.info_notes if n.code != "UNVERIFIED_BENCHMARK_PROVENANCE"]
    validated.benchmark_id = benchmark_id
    validated._benchmark_provenance = _BenchmarkProvenance(
        benchmark_id=benchmark_id,
        source="registered_benchmark",
        dataset_sha256=actual_sha,
        n_rows=len(validated.ground_truth_cols),
        gt_digest=_compute_gt_digest(validated.ground_truth_cols),
        _seal=_PROVENANCE_SEAL,
    )
    return report, validated


def _build_synthetic_ground_truth_fixture(
    df: pd.DataFrame,
    *,
    fixture_name: str,
) -> Tuple[ValidationReport, ValidatedDataset]:
    """Internal test-only helper to construct a sealed synthetic ground-truth fixture.

    NOT exported in `src.app_core.__all__` and NOT available as a user-facing operating mode.
    Allows deterministic unit tests to exercise `evaluate_ground_truth()` metric math without
    weakening the production provenance boundary or adding an `allow_unverified` API escape hatch.
    """
    if not isinstance(fixture_name, str) or not fixture_name.strip():
        raise ValueError("fixture_name must be a non-empty string.")
    report, validated = validate_dataset(
        df,
        mode=OperatingMode.GROUND_TRUTH_BENCHMARK,
        is_validated_benchmark=True,
    )
    if not report.is_valid or validated is None or validated.ground_truth_cols is None:
        msgs = "; ".join(f"[{e.code}] {e.message}" for e in report.errors)
        raise ValueError(f"Synthetic test fixture '{fixture_name}' failed validation: {msgs}")

    fid = f"test_fixture:{fixture_name.strip()}"
    validated.benchmark_id = fid
    validated._benchmark_provenance = _BenchmarkProvenance(
        benchmark_id=fid,
        source="synthetic_test_fixture",
        dataset_sha256=None,
        n_rows=len(validated.ground_truth_cols),
        gt_digest=_compute_gt_digest(validated.ground_truth_cols),
        _seal=_PROVENANCE_SEAL,
    )
    return report, validated
