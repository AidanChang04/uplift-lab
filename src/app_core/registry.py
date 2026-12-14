"""Frozen Checkpoint 10 model registry, SHA-256 verification, and unified prediction adapters."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from src.models.propensity_or_logit_boost import PropensityAwareORLogitBoost

from .config import (
    CANONICAL_FEATURES,
    CP10_MANIFEST_PATH,
    CP10_MODELS_DIR,
    MODEL_SPECS,
    ModelSpec,
    resolve_model_id,
)
from .preprocessing import prepare_canonical_dataframe, prepare_s_learner_counterfactuals


class ArtifactIntegrityError(RuntimeError):
    """Raised when a frozen artifact is missing, corrupted, hash-mismatched, or type-incompatible."""


@dataclass
class PredictionResult:
    """Standardised prediction output across all five heterogeneous uplift model artifacts."""

    model_id: str
    display_name: str
    uplift: np.ndarray
    p_control: Optional[np.ndarray] = None
    p_treatment: Optional[np.ndarray] = None
    propensity: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseUpliftAdapter(ABC):
    """Unified read-only serving interface wrapping an unmodified frozen model artifact."""

    def __init__(self, spec: ModelSpec, artifact: Any, artifact_sha256: str) -> None:
        self.spec = spec
        self.artifact = artifact
        self.artifact_sha256 = artifact_sha256
        self._validate_artifact()

    @abstractmethod
    def _validate_artifact(self) -> None:
        """Verify that the deserialized artifact has the exact expected structure."""

    @abstractmethod
    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        """Produce uplift (and supported auxiliary probabilities) on canonical 10-feature input."""

    def _base_metadata(self) -> Dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "display_name": self.spec.display_name,
            "filename": self.spec.filename,
            "selected_rounds": self.spec.selected_rounds,
            "artifact_sha256": self.artifact_sha256,
            "supports_potential_proba": self.spec.supports_potential_proba,
            "supports_propensity": self.spec.supports_propensity,
            "theoretical_notes": self.spec.theoretical_notes,
        }


class SLearnerAdapter(BaseUpliftAdapter):
    """Adapter for cp10_s_learner.joblib (11-feature counterfactual LGBMClassifier)."""

    def _validate_artifact(self) -> None:
        if not isinstance(self.artifact, LGBMClassifier):
            raise ArtifactIntegrityError(f"Expected LGBMClassifier for S-Learner, got {type(self.artifact).__name__}.")
        if getattr(self.artifact, "n_features_in_", None) != 11:
            raise ArtifactIntegrityError(f"S-Learner expected 11 features, found {getattr(self.artifact, 'n_features_in_', None)}.")

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        X1, X0 = prepare_s_learner_counterfactuals(X_canonical)
        p1 = self.artifact.predict_proba(X1)[:, 1].astype(np.float64)
        p0 = self.artifact.predict_proba(X0)[:, 1].astype(np.float64)
        uplift = (p1 - p0).astype(np.float64)
        return PredictionResult(
            model_id=self.spec.model_id,
            display_name=self.spec.display_name,
            uplift=uplift,
            p_control=p0,
            p_treatment=p1,
            propensity=None,
            metadata=self._base_metadata(),
        )


class TLearnerAdapter(BaseUpliftAdapter):
    """Adapter for cp10_t_learner.joblib (dict of control_model & treatment_model LGBMClassifiers)."""

    def _validate_artifact(self) -> None:
        if not isinstance(self.artifact, dict):
            raise ArtifactIntegrityError(f"Expected dict for T-Learner, got {type(self.artifact).__name__}.")
        for key in ("control_model", "treatment_model"):
            if key not in self.artifact or not isinstance(self.artifact[key], LGBMClassifier):
                raise ArtifactIntegrityError(f"T-Learner bundle missing valid LGBMClassifier '{key}'.")

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        X = prepare_canonical_dataframe(X_canonical)
        p1 = self.artifact["treatment_model"].predict_proba(X)[:, 1].astype(np.float64)
        p0 = self.artifact["control_model"].predict_proba(X)[:, 1].astype(np.float64)
        uplift = (p1 - p0).astype(np.float64)
        return PredictionResult(
            model_id=self.spec.model_id,
            display_name=self.spec.display_name,
            uplift=uplift,
            p_control=p0,
            p_treatment=p1,
            propensity=None,
            metadata=self._base_metadata(),
        )


class XLearnerAdapter(BaseUpliftAdapter):
    """Adapter for cp10_x_learner.joblib (dict of 2 LGBMRegressors + 5 propensity LGBMClassifiers)."""

    def _validate_artifact(self) -> None:
        if not isinstance(self.artifact, dict):
            raise ArtifactIntegrityError(f"Expected dict for X-Learner, got {type(self.artifact).__name__}.")
        for key in ("control_effect_model", "treatment_effect_model"):
            if key not in self.artifact or not isinstance(self.artifact[key], LGBMRegressor):
                raise ArtifactIntegrityError(f"X-Learner bundle missing valid LGBMRegressor '{key}'.")
        p_mods = self.artifact.get("propensity_models")
        if not isinstance(p_mods, list) or not p_mods or not all(isinstance(m, LGBMClassifier) for m in p_mods):
            raise ArtifactIntegrityError("X-Learner bundle missing valid propensity_models list.")
        clip = self.artifact.get("propensity_clip")
        if not isinstance(clip, (tuple, list)) or len(clip) != 2 or not (0.0 < clip[0] < clip[1] < 1.0):
            raise ArtifactIntegrityError(f"X-Learner bundle has invalid propensity_clip: {clip}.")

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        X = prepare_canonical_dataframe(X_canonical)
        lo, hi = self.artifact["propensity_clip"]
        e_raw = np.mean([m.predict_proba(X)[:, 1] for m in self.artifact["propensity_models"]], axis=0)
        e_hat = np.clip(np.asarray(e_raw, dtype=np.float64), lo, hi)
        tau0 = self.artifact["control_effect_model"].predict(X).astype(np.float64)
        tau1 = self.artifact["treatment_effect_model"].predict(X).astype(np.float64)
        uplift = (e_hat * tau0 + (1.0 - e_hat) * tau1).astype(np.float64)
        return PredictionResult(
            model_id=self.spec.model_id,
            display_name=self.spec.display_name,
            uplift=uplift,
            p_control=None,
            p_treatment=None,
            propensity=e_hat,
            metadata=self._base_metadata(),
        )


class DRLearnerAdapter(BaseUpliftAdapter):
    """Adapter for cp10_dr_learner.joblib (direct 10-feature LGBMRegressor)."""

    def _validate_artifact(self) -> None:
        if not isinstance(self.artifact, LGBMRegressor):
            raise ArtifactIntegrityError(f"Expected LGBMRegressor for DR-Learner, got {type(self.artifact).__name__}.")
        if getattr(self.artifact, "n_features_in_", None) != len(CANONICAL_FEATURES):
            raise ArtifactIntegrityError(f"DR-Learner expected {len(CANONICAL_FEATURES)} features.")

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        X = prepare_canonical_dataframe(X_canonical)
        uplift = self.artifact.predict(X).astype(np.float64)
        return PredictionResult(
            model_id=self.spec.model_id,
            display_name=self.spec.display_name,
            uplift=uplift,
            p_control=None,
            p_treatment=None,
            propensity=None,
            metadata=self._base_metadata(),
        )


class PropensityORLogitBoostAdapter(BaseUpliftAdapter):
    """Adapter for cp10_propensity_or_logit_boost.joblib (PropensityAwareORLogitBoost)."""

    def _validate_artifact(self) -> None:
        if not isinstance(self.artifact, PropensityAwareORLogitBoost):
            raise ArtifactIntegrityError(
                f"Expected PropensityAwareORLogitBoost, got {type(self.artifact).__name__}."
            )
        if tuple(self.artifact.feature_names_ or ()) != CANONICAL_FEATURES:
            raise ArtifactIntegrityError(
                f"Propensity-OR-LogitBoost feature_names_ mismatch: {self.artifact.feature_names_}."
            )

    def predict(self, X_canonical: pd.DataFrame) -> PredictionResult:
        X = prepare_canonical_dataframe(X_canonical)
        e_hat = self.artifact.predict_propensity(X).astype(np.float64)
        p0, p1 = self.artifact.predict_proba_potential(X, propensity=e_hat)
        p0 = p0.astype(np.float64)
        p1 = p1.astype(np.float64)
        uplift = (p1 - p0).astype(np.float64)
        return PredictionResult(
            model_id=self.spec.model_id,
            display_name=self.spec.display_name,
            uplift=uplift,
            p_control=p0,
            p_treatment=p1,
            propensity=e_hat,
            metadata=self._base_metadata(),
        )


_ADAPTER_MAP = {
    "s_learner": SLearnerAdapter,
    "t_learner": TLearnerAdapter,
    "x_learner": XLearnerAdapter,
    "dr_learner": DRLearnerAdapter,
    "propensity_or_logit_boost": PropensityORLogitBoostAdapter,
}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Manifest-verified loader and cache for the five frozen Checkpoint 10 uplift models."""

    def __init__(
        self,
        models_dir: Path = CP10_MODELS_DIR,
        manifest_path: Path = CP10_MANIFEST_PATH,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.manifest_path = Path(manifest_path)
        self._manifest: Optional[Dict[str, Any]] = None
        self._cache: Dict[str, BaseUpliftAdapter] = {}

    @property
    def manifest(self) -> Dict[str, Any]:
        if self._manifest is None:
            if not self.manifest_path.is_file():
                raise ArtifactIntegrityError(f"Frozen manifest not found at {self.manifest_path}.")
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                self._manifest = json.load(f)
        return self._manifest

    def list_model_ids(self) -> List[str]:
        return list(MODEL_SPECS.keys())

    def verify_artifact_hash(self, model_id: str) -> str:
        """Verify an artifact's SHA-256 hash against checkpoint10_frozen_manifest.json."""
        mid = resolve_model_id(model_id)
        spec = MODEL_SPECS[mid]
        fpath = self.models_dir / spec.filename
        if not fpath.is_file():
            raise ArtifactIntegrityError(f"Frozen model file missing: {fpath}.")

        expected_map = self.manifest.get("model_file_sha256", {})
        if spec.filename not in expected_map:
            raise ArtifactIntegrityError(f"Artifact '{spec.filename}' absent from frozen manifest.")

        actual_sha = compute_file_sha256(fpath)
        expected_sha = expected_map[spec.filename]
        if actual_sha != expected_sha:
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for '{spec.filename}': expected {expected_sha}, got {actual_sha}."
            )
        return actual_sha

    def load_model(self, model_id: str, verify_hash: bool = True) -> BaseUpliftAdapter:
        """Verify SHA-256, load frozen artifact, wrap in its concrete adapter, and cache.

        Never silently falls back to a different model on failure.
        """
        mid = resolve_model_id(model_id)
        if mid in self._cache:
            return self._cache[mid]

        spec = MODEL_SPECS[mid]
        fpath = self.models_dir / spec.filename
        if not fpath.is_file():
            raise ArtifactIntegrityError(f"Frozen model file missing: {fpath}.")
        sha = self.verify_artifact_hash(mid) if verify_hash else compute_file_sha256(fpath)

        try:
            raw_artifact = joblib.load(fpath)
        except Exception as exc:
            raise ArtifactIntegrityError(f"Failed to deserialize frozen artifact '{fpath}': {exc}") from exc

        adapter_cls = _ADAPTER_MAP[mid]
        adapter = adapter_cls(spec=spec, artifact=raw_artifact, artifact_sha256=sha)
        self._cache[mid] = adapter
        return adapter

    def load_all_models(self, verify_hash: bool = True) -> Dict[str, BaseUpliftAdapter]:
        """Load and verify all five frozen Checkpoint 10 models."""
        return {mid: self.load_model(mid, verify_hash=verify_hash) for mid in MODEL_SPECS}
