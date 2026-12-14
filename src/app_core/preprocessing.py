"""Canonical feature ordering and serving-safe input formatting (no extraneous transforms)."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
import pandas as pd

from .config import CANONICAL_FEATURES, FEATURE_SPECS, S_LEARNER_FEATURES
from .validation import ValidatedDataset


def prepare_canonical_dataframe(data: Union[ValidatedDataset, pd.DataFrame]) -> pd.DataFrame:
    """Return a clean copy of the 10 canonical features in exact training order and dtypes.

    Does NOT apply scaling, PCA, or any transformation absent from the frozen CP10 pipelines.
    """
    src_df = data.features_raw if isinstance(data, ValidatedDataset) else data
    if not isinstance(src_df, pd.DataFrame):
        raise TypeError(f"Expected ValidatedDataset or DataFrame, got {type(src_df).__name__}.")

    missing = [c for c in CANONICAL_FEATURES if c not in src_df.columns]
    if missing:
        raise ValueError(f"Cannot build canonical feature frame; missing columns: {missing}.")

    out = pd.DataFrame(index=range(len(src_df)))
    for col in CANONICAL_FEATURES:
        spec = FEATURE_SPECS[col]
        arr = pd.to_numeric(src_df[col], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite value encountered in canonical feature '{col}'.")
        if spec.kind in ("binary", "integer"):
            if np.any(arr != np.floor(arr)):
                raise ValueError(f"Non-integer value encountered in '{col}'.")
            out[col] = arr.astype(np.int64)
        else:
            out[col] = arr.astype(np.float64)

    assert tuple(out.columns) == CANONICAL_FEATURES
    return out


def prepare_s_learner_counterfactuals(X_canonical: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construct exact 11-column counterfactual frames (T=1, T=0) for S-Learner inference."""
    if tuple(X_canonical.columns) != CANONICAL_FEATURES:
        X_canonical = prepare_canonical_dataframe(X_canonical)

    X_treated = X_canonical.copy()
    X_treated["treatment"] = np.ones(len(X_canonical), dtype=np.int64)

    X_control = X_canonical.copy()
    X_control["treatment"] = np.zeros(len(X_canonical), dtype=np.int64)

    assert tuple(X_treated.columns) == S_LEARNER_FEATURES
    assert tuple(X_control.columns) == S_LEARNER_FEATURES
    return X_treated, X_control


def prepare_numpy_matrix(X_canonical: pd.DataFrame) -> np.ndarray:
    """Convert canonical 10-feature DataFrame to a float64 NumPy matrix preserving exact column order."""
    if tuple(X_canonical.columns) != CANONICAL_FEATURES:
        X_canonical = prepare_canonical_dataframe(X_canonical)
    arr = X_canonical.to_numpy(dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[1] != len(CANONICAL_FEATURES):
        raise ValueError(f"Expected (n, {len(CANONICAL_FEATURES)}) array, got {arr.shape}.")
    return arr
