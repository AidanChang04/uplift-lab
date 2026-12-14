"""Centralised configuration, feature contracts, OOD reference stats, and frozen CP10 paths."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple


# Centralised repository paths (resolved relative to this file; never uses cwd-dependent "../")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

CP9_DATASET_PATH: Path = DATA_DIR / "synthetic" / "checkpoint9" / "telecom_uplift_cp9_obs.parquet"
CP10_FRESH_TEST_PATH: Path = DATA_DIR / "synthetic" / "checkpoint10" / "telecom_uplift_cp10_fresh_test.parquet"

CP10_RESULTS_DIR: Path = REPORTS_DIR / "results" / "or_logit_boost" / "checkpoint10"
CP10_MODELS_DIR: Path = CP10_RESULTS_DIR / "models"
CP10_MANIFEST_PATH: Path = CP10_RESULTS_DIR / "checkpoint10_frozen_manifest.json"
CP10_TESTA_PREDS_PATH: Path = CP10_RESULTS_DIR / "checkpoint10_testA_predictions.parquet"
CP10_TESTB_PREDS_PATH: Path = CP10_RESULTS_DIR / "checkpoint10_testB_predictions.parquet"


class OperatingMode(str, Enum):
    """Explicit operating modes separating production scoring from observational and benchmark evaluation."""

    PRODUCTION_SCORING = "production_scoring"
    OBSERVATIONAL_AUDIT = "observational_audit"
    GROUND_TRUTH_BENCHMARK = "ground_truth_benchmark"


CANONICAL_FEATURES: Tuple[str, ...] = (
    "tenure_months",
    "monthly_spend",
    "data_usage_gb",
    "call_minutes",
    "complaint_count",
    "contract_type",
    "payment_delay",
    "engagement_score",
    "churn_risk",
    "campaign_eligible",
)

CUSTOMER_ID_COL: str = "customer_id"
OBSERVATIONAL_COLS: Tuple[str, ...] = ("treatment", "conversion")
GROUND_TRUTH_COLS: Tuple[str, ...] = ("p_control", "p_treatment", "true_uplift")
OPTIONAL_TRUE_PROPENSITY_COL: str = "true_propensity"

# Column order expected internally by S-Learner (10 features + treatment)
S_LEARNER_FEATURES: Tuple[str, ...] = CANONICAL_FEATURES + ("treatment",)


@dataclass(frozen=True)
class FeatureSpec:
    """Domain contract and CP9 80k training reference distribution for a single input feature."""

    name: str
    kind: str  # "binary", "integer", "continuous"
    domain_min: Optional[float]
    domain_max: Optional[float]
    train_min: float
    train_max: float
    train_mean: float
    train_std: float
    train_q01: float
    train_q05: float
    train_q50: float
    train_q95: float
    train_q99: float


# Empirical reference statistics extracted from the exact 80,000-row CP9 training partition (full float64 precision)
FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "tenure_months": FeatureSpec(
        name="tenure_months", kind="integer", domain_min=0.0, domain_max=None,
        train_min=1.0, train_max=120.0, train_mean=60.3839375, train_std=34.68991239353837,
        train_q01=2.0, train_q05=7.0, train_q50=60.0, train_q95=114.0, train_q99=119.0,
    ),
    "monthly_spend": FeatureSpec(
        name="monthly_spend", kind="continuous", domain_min=0.0, domain_max=None,
        train_min=2.8727837661896825, train_max=467.59109616761265,
        train_mean=99.86323448066216, train_std=49.81986597949564,
        train_q01=20.880544341571408, train_q05=34.24259179696651, train_q50=91.6500060746315,
        train_q95=192.85943665381993, train_q99=251.67839935920142,
    ),
    "data_usage_gb": FeatureSpec(
        name="data_usage_gb", kind="continuous", domain_min=0.0, domain_max=None,
        train_min=0.463864652713344, train_max=120.77281056473562,
        train_mean=23.928191063618367, train_std=13.830406266697521,
        train_q01=3.4828890998688227, train_q05=6.604932420237635, train_q50=21.33260328999993,
        train_q95=50.45052907143801, train_q99=67.10328889367922,
    ),
    "call_minutes": FeatureSpec(
        name="call_minutes", kind="continuous", domain_min=0.0, domain_max=None,
        train_min=0.8605955836000908, train_max=1773.6759078964258,
        train_mean=300.3910568425533, train_std=173.69711026298683,
        train_q01=43.997247156245486, train_q05=82.03850792209106, train_q50=266.84001995252936,
        train_q95=630.2931123070741, train_q99=837.365719423899,
    ),
    "complaint_count": FeatureSpec(
        name="complaint_count", kind="integer", domain_min=0.0, domain_max=None,
        train_min=0.0, train_max=8.0, train_mean=1.200625, train_std=1.0944700008142223,
        train_q01=0.0, train_q05=0.0, train_q50=1.0, train_q95=3.0, train_q99=4.0,
    ),
    "contract_type": FeatureSpec(
        name="contract_type", kind="binary", domain_min=0.0, domain_max=1.0,
        train_min=0.0, train_max=1.0, train_mean=0.6528, train_std=0.47608296880629414,
        train_q01=0.0, train_q05=0.0, train_q50=1.0, train_q95=1.0, train_q99=1.0,
    ),
    "payment_delay": FeatureSpec(
        name="payment_delay", kind="integer", domain_min=0.0, domain_max=None,
        train_min=0.0, train_max=7.0, train_mean=0.8014875, train_std=0.8931070808402389,
        train_q01=0.0, train_q05=0.0, train_q50=1.0, train_q95=2.0, train_q99=3.0,
    ),
    "engagement_score": FeatureSpec(
        name="engagement_score", kind="continuous", domain_min=0.0, domain_max=100.0,
        train_min=0.0004110772045096134, train_max=99.99638906271095,
        train_mean=49.98060892458626, train_std=28.868298152183907,
        train_q01=0.9665042295302847, train_q05=5.01364839596069, train_q50=49.917148769039464,
        train_q95=94.92952579392744, train_q99=98.99747959467008,
    ),
    "churn_risk": FeatureSpec(
        name="churn_risk", kind="continuous", domain_min=0.0, domain_max=1.0,
        train_min=5.833399573385023e-07, train_max=0.9999871952083265,
        train_mean=0.4987618382438103, train_std=0.2889294917762842,
        train_q01=0.010008377658038078, train_q05=0.05003781753437208, train_q50=0.497917656923767,
        train_q95=0.9488215223443798, train_q99=0.9899411263408308,
    ),
    "campaign_eligible": FeatureSpec(
        name="campaign_eligible", kind="binary", domain_min=0.0, domain_max=1.0,
        train_min=0.0, train_max=1.0, train_mean=0.8518875, train_std=0.3552136885781668,
        train_q01=0.0, train_q05=0.0, train_q50=1.0, train_q95=1.0, train_q99=1.0,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a frozen Checkpoint 10 uplift model artifact."""

    model_id: str
    display_name: str
    filename: str
    prediction_col: str
    selected_rounds: int
    supports_potential_proba: bool
    supports_propensity: bool
    theoretical_notes: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "s_learner": ModelSpec(
        model_id="s_learner",
        display_name="S-Learner",
        filename="cp10_s_learner.joblib",
        prediction_col="s_learner_uplift",
        selected_rounds=300,
        supports_potential_proba=True,
        supports_propensity=False,
        theoretical_notes="Single LightGBM classifier with treatment indicator; counterfactual difference p(Y=1|X,T=1) - p(Y=1|X,T=0).",
    ),
    "t_learner": ModelSpec(
        model_id="t_learner",
        display_name="T-Learner",
        filename="cp10_t_learner.joblib",
        prediction_col="t_learner_uplift",
        selected_rounds=75,
        supports_potential_proba=True,
        supports_propensity=False,
        theoretical_notes="Two separate LightGBM classifiers for treated and control arms; sensitive to regularisation bias under confounding.",
    ),
    "x_learner": ModelSpec(
        model_id="x_learner",
        display_name="X-Learner",
        filename="cp10_x_learner.joblib",
        prediction_col="x_learner_uplift",
        selected_rounds=75,
        supports_potential_proba=False,
        supports_propensity=True,
        theoretical_notes="Two-stage imputed-effect learner combining tau0 and tau1 via 5-fold cross-fitted propensity e_hat(x) clipped to [0.02, 0.98].",
    ),
    "dr_learner": ModelSpec(
        model_id="dr_learner",
        display_name="DR-Learner",
        filename="cp10_dr_learner.joblib",
        prediction_col="dr_learner_uplift",
        selected_rounds=25,
        supports_potential_proba=False,
        supports_propensity=False,
        theoretical_notes="Doubly robust AIPW pseudo-outcome regressor (Stage-1 cross-fitted); higher variance in weak-overlap tails.",
    ),
    "propensity_or_logit_boost": ModelSpec(
        model_id="propensity_or_logit_boost",
        display_name="Propensity-OR-LogitBoost",
        filename="cp10_propensity_or_logit_boost.joblib",
        prediction_col="propensity_or_logit_boost_uplift",
        selected_rounds=50,
        supports_potential_proba=True,
        supports_propensity=True,
        theoretical_notes=(
            "Experimental propensity-centred Bernoulli causal boosting extension; strictly convex and bounded-weight, "
            "NOT doubly robust and NOT globally Neyman-orthogonal."
        ),
    ),
}

MODEL_ID_ALIASES: Dict[str, str] = {
    **{k: k for k in MODEL_SPECS},
    **{spec.display_name.lower(): k for k, spec in MODEL_SPECS.items()},
    "prop-or-logitboost": "propensity_or_logit_boost",
    "or_logit_boost": "propensity_or_logit_boost",
}

DEFAULT_MODEL_ID: str = "x_learner"

VALIDATED_BENCHMARK_DATASETS: Dict[str, Dict[str, object]] = {
    "cp10_fresh_holdout_testB": {
        "label": "Checkpoint 10 Fresh Untouched Holdout (Test B, 20k)",
        "path": CP10_FRESH_TEST_PATH,
        "dataset_sha256": "94e13bf529377e77f0d8ac37e8879d43bcfecb308e34557e7213ec7c2bafc781",
        "predictions_path": CP10_TESTB_PREDS_PATH,
        "is_untouched_holdout": True,
    },
    "cp9_paired_testA": {
        "label": "Checkpoint 9 Paired Observational Test (Test A, 20k — previously evaluated)",
        "path": CP9_DATASET_PATH,
        "dataset_sha256": "aaafd019aeeb5374ed76856d25ffdad08762fe9d23562a92a0f399e9709cf714",
        "split_filter": "test",
        "predictions_path": CP10_TESTA_PREDS_PATH,
        "is_untouched_holdout": False,
    },
}


def resolve_model_id(identifier: str) -> str:
    """Resolve a canonical model_id or display name to a supported model_id."""
    key = identifier.strip().lower()
    if key not in MODEL_ID_ALIASES:
        supported = ", ".join(MODEL_SPECS.keys())
        raise KeyError(f"Unsupported model identifier '{identifier}'. Supported models: {supported}")
    return MODEL_ID_ALIASES[key]
