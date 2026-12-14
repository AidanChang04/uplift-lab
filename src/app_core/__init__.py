"""Production-oriented, Streamlit-free ML serving and evaluation backend for frozen CP10 models."""

from .config import (
    CANONICAL_FEATURES,
    DEFAULT_MODEL_ID,
    FEATURE_SPECS,
    MODEL_SPECS,
    OperatingMode,
    VALIDATED_BENCHMARK_DATASETS,
    resolve_model_id,
)
from .evaluation import (
    GroundTruthEvaluationResult,
    OBSERVATIONAL_CAUSAL_ASSUMPTIONS,
    ObservationalEvaluationResult,
    evaluate_ground_truth,
    evaluate_observational,
)
from .inference import MultiModelScoredBatch, PredictionIntegrityError, UpliftInferenceService
from .policy import (
    CampaignEconomics,
    PolicySimulationResult,
    find_profit_maximising_policy,
    simulate_policy_curve,
    simulate_single_budget,
)
from .preprocessing import (
    prepare_canonical_dataframe,
    prepare_numpy_matrix,
    prepare_s_learner_counterfactuals,
)
from .ranking import rank_customers, summarize_uplift_deciles
from .registry import (
    ArtifactIntegrityError,
    BaseUpliftAdapter,
    DRLearnerAdapter,
    ModelRegistry,
    PredictionResult,
    PropensityORLogitBoostAdapter,
    SLearnerAdapter,
    TLearnerAdapter,
    XLearnerAdapter,
)
from .validation import (
    UntrustedBenchmarkError,
    ValidatedDataset,
    ValidationIssue,
    ValidationReport,
    load_validated_benchmark,
    validate_dataset,
)

__all__ = [
    "CANONICAL_FEATURES",
    "DEFAULT_MODEL_ID",
    "FEATURE_SPECS",
    "MODEL_SPECS",
    "OperatingMode",
    "VALIDATED_BENCHMARK_DATASETS",
    "resolve_model_id",
    "UntrustedBenchmarkError",
    "ValidationIssue",
    "ValidationReport",
    "ValidatedDataset",
    "validate_dataset",
    "load_validated_benchmark",
    "prepare_canonical_dataframe",
    "prepare_numpy_matrix",
    "prepare_s_learner_counterfactuals",
    "ArtifactIntegrityError",
    "PredictionResult",
    "BaseUpliftAdapter",
    "SLearnerAdapter",
    "TLearnerAdapter",
    "XLearnerAdapter",
    "DRLearnerAdapter",
    "PropensityORLogitBoostAdapter",
    "ModelRegistry",
    "PredictionIntegrityError",
    "MultiModelScoredBatch",
    "UpliftInferenceService",
    "rank_customers",
    "summarize_uplift_deciles",
    "CampaignEconomics",
    "PolicySimulationResult",
    "simulate_single_budget",
    "simulate_policy_curve",
    "find_profit_maximising_policy",
    "OBSERVATIONAL_CAUSAL_ASSUMPTIONS",
    "GroundTruthEvaluationResult",
    "ObservationalEvaluationResult",
    "evaluate_ground_truth",
    "evaluate_observational",
]
