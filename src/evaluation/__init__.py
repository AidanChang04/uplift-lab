"""Causal model-selection and propensity-adjusted validation utilities."""

from .causal_selection import (
    compute_dr_criteria,
    compute_ipw_qini,
    compute_r_loss,
    fit_fold_causal_nuisances,
    verify_causal_selection_criteria,
)

__all__ = [
    "fit_fold_causal_nuisances",
    "compute_r_loss",
    "compute_ipw_qini",
    "compute_dr_criteria",
    "verify_causal_selection_criteria",
]
