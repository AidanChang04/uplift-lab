"""Dataset loading, upload parsing, validation orchestration, and immutable benchmark caching."""

from __future__ import annotations

import hashlib
import io
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.app_core.config import (
    CANONICAL_FEATURES,
    FEATURE_SPECS,
    OperatingMode,
    VALIDATED_BENCHMARK_DATASETS,
)
from src.app_core.validation import (
    ValidatedDataset,
    ValidationReport,
    load_validated_benchmark,
    validate_dataset,
)

# Official synthetic demo benchmark (registered untouched CP10 holdout)
DEMO_BENCHMARK_ID: str = "cp10_fresh_holdout_testB"


@st.cache_resource(max_entries=2, show_spinner=False)
def _load_immutable_benchmark_resource(benchmark_id: str) -> Tuple[ValidationReport, ValidatedDataset]:
    """Load and SHA-256-verify a registered benchmark once per server process.

    Cached via @st.cache_resource (not @st.cache_data) so the in-process opaque
    `_PROVENANCE_SEAL` sentinel is preserved without pickle serialization.
    NEVER return these cached objects directly to page code; always clone via
    `_defensive_copy_benchmark()` first.
    """
    return load_validated_benchmark(benchmark_id)


def _defensive_copy_report(report: ValidationReport) -> ValidationReport:
    return ValidationReport(
        mode=report.mode,
        is_valid=report.is_valid,
        n_rows=report.n_rows,
        errors=list(report.errors),
        ood_warnings=list(report.ood_warnings),
        info_notes=list(report.info_notes),
        ood_row_mask=report.ood_row_mask.copy() if report.ood_row_mask is not None else None,
        ood_feature_summary=(
            report.ood_feature_summary.copy(deep=True)
            if report.ood_feature_summary is not None
            else None
        ),
    )


def _defensive_copy_benchmark(
    report: ValidationReport,
    validated: ValidatedDataset,
) -> Tuple[ValidationReport, ValidatedDataset]:
    """Return an isolated defensive deep-copy of a cached benchmark while preserving its frozen provenance token.

    Any mutation to the returned DataFrames/Series/arrays cannot modify the shared
    @st.cache_resource object, and any mutation to ground_truth_cols or benchmark_id
    on the returned copy is immediately detected by `verify_ground_truth_provenance()`.
    """
    report_copy = _defensive_copy_report(report)
    validated_copy = ValidatedDataset(
        mode=validated.mode,
        features_raw=validated.features_raw.copy(deep=True),
        customer_ids=validated.customer_ids.copy(deep=True),
        has_original_customer_id=validated.has_original_customer_id,
        observational_cols=(
            validated.observational_cols.copy(deep=True)
            if validated.observational_cols is not None
            else None
        ),
        ground_truth_cols=(
            validated.ground_truth_cols.copy(deep=True)
            if validated.ground_truth_cols is not None
            else None
        ),
        true_propensity=(
            validated.true_propensity.copy()
            if validated.true_propensity is not None
            else None
        ),
        report=report_copy,
        benchmark_id=validated.benchmark_id,
        _benchmark_provenance=validated._benchmark_provenance,  # frozen dataclass with _seal & gt_digest
    )
    return report_copy, validated_copy


def load_registered_benchmark(
    benchmark_id: str = DEMO_BENCHMARK_ID,
) -> Tuple[ValidationReport, ValidatedDataset, str, str]:
    """Load a SHA-256-verified registered synthetic benchmark as a defensive copy.

    Returns `(report, validated_copy, dataset_key, human_label)`.
    """
    cached_report, cached_validated = _load_immutable_benchmark_resource(benchmark_id)
    report, validated = _defensive_copy_benchmark(cached_report, cached_validated)
    meta = VALIDATED_BENCHMARK_DATASETS[benchmark_id]
    sha = str(meta.get("dataset_sha256", ""))[:16]
    dataset_key = f"benchmark:{benchmark_id}:{sha}"
    label = str(meta["label"])
    return report, validated, dataset_key, label


def parse_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV or Parquet byte payload into a DataFrame."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")
    lower = filename.strip().lower()
    buf = io.BytesIO(file_bytes)
    if lower.endswith(".csv"):
        try:
            return pd.read_csv(buf)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV file '{filename}': {exc}") from exc
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        try:
            return pd.read_parquet(buf)
        except Exception as exc:
            raise ValueError(f"Failed to parse Parquet file '{filename}': {exc}") from exc
    raise ValueError(
        f"Unsupported file format for '{filename}'. Please upload a .csv or .parquet file."
    )


def compute_dataframe_fingerprint(df: pd.DataFrame, mode: OperatingMode) -> str:
    """Compute a deterministic SHA-256 cache key over a DataFrame's schema, values, and operating mode."""
    h = hashlib.sha256()
    h.update(mode.value.encode("utf-8"))
    h.update(("|".join(str(c) for c in df.columns)).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    h.update(row_hashes.tobytes())
    return f"upload:{mode.value}:{h.hexdigest()[:20]}"


def validate_uploaded_dataset(
    df: pd.DataFrame,
    mode: OperatingMode,
) -> Tuple[ValidationReport, Optional[ValidatedDataset], str]:
    """Validate an uploaded DataFrame strictly in PRODUCTION_SCORING or OBSERVATIONAL_AUDIT mode.

    Uploaded files are never allowed to invoke GROUND_TRUTH_BENCHMARK mode or set
    `is_validated_benchmark=True`. Delegates all validation strictly to `src.app_core.validation`.
    """
    if mode == OperatingMode.GROUND_TRUTH_BENCHMARK:
        raise ValueError(
            "Uploaded files cannot use GROUND_TRUTH_BENCHMARK mode. Use Production Scoring or "
            "Observational Audit for uploads, or load a registered benchmark via load_registered_benchmark()."
        )
    report, validated = validate_dataset(
        df,
        mode=mode,
        is_validated_benchmark=False,
    )
    key = compute_dataframe_fingerprint(df, mode=mode)
    return report, validated, key


def make_sample_csv_template(n_rows: int = 25, seed: int = 42) -> Tuple[pd.DataFrame, bytes]:
    """Generate a deterministic synthetic example CSV containing ONLY the 10 canonical input features.

    Records are drawn strictly within canonical `FEATURE_SPECS` reference bounds (`train_q05` to
    `train_q95`) so users can test Production Scoring uploads immediately. Contains NO treatment,
    conversion, potential-outcome, or ground-truth columns.
    """
    if n_rows < 1:
        raise ValueError("n_rows must be >= 1.")
    rng = np.random.default_rng(seed)
    data = {}
    for col in CANONICAL_FEATURES:
        spec = FEATURE_SPECS[col]
        if spec.kind == "binary":
            data[col] = rng.binomial(1, spec.train_mean, size=n_rows).astype(np.int64)
        elif spec.kind == "integer":
            lo = int(max(spec.domain_min or 0.0, spec.train_q05))
            hi = int(max(lo + 1, spec.train_q95))
            data[col] = rng.integers(lo, hi + 1, size=n_rows, dtype=np.int64)
        else:
            lo = float(max(spec.domain_min if spec.domain_min is not None else spec.train_q05, spec.train_q05))
            hi = float(min(spec.domain_max if spec.domain_max is not None else spec.train_q95, spec.train_q95))
            vals = rng.uniform(lo, hi, size=n_rows)
            data[col] = np.round(vals, 4)

    df = pd.DataFrame(data, columns=list(CANONICAL_FEATURES))
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return df, csv_bytes
