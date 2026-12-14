"""Custom uplift and CATE model implementations."""

from .or_logit_boost import (
    BaselineRLearner,
    MegaFonGeometryTransformer,
    ORLogitBoost,
    bernoulli_causal_grad_hess,
    bernoulli_causal_loss,
    safe_expit,
    safe_logit,
    verify_grad_hess_finite_diff,
)

__all__ = [
    "BaselineRLearner",
    "MegaFonGeometryTransformer",
    "ORLogitBoost",
    "bernoulli_causal_grad_hess",
    "bernoulli_causal_loss",
    "safe_expit",
    "safe_logit",
    "verify_grad_hess_finite_diff",
]
