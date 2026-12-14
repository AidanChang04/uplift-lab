"""Campaign targeting policy simulation and financial return estimation.

IMPORTANT INTERPRETATION NOTICE:
All incremental conversions, incremental revenue, and net return outputs produced by
`simulate_policy_curve` and `simulate_single_budget` are MODEL-ESTIMATED EXPECTATIONS
computed from predicted uplift (sum of predicted_uplift among selected customers).
They are NOT realised or observed campaign outcomes. Counterfactual outcomes for
individual customers are never observed in real-world deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd


DEFAULT_BUDGET_PCTS: Sequence[float] = (0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0)


@dataclass(frozen=True)
class CampaignEconomics:
    """Unit campaign economics for model-estimated financial simulation.

    Cost convention:
      Each targeted customer incurs `contact_cost + offer_cost`.
      Each model-estimated incremental conversion generates `conversion_value`.
      A customer is model-estimated profitable to target when:
          predicted_uplift * conversion_value > (contact_cost + offer_cost).
    """

    conversion_value: float = 50.0
    contact_cost: float = 0.50
    offer_cost: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("conversion_value", self.conversion_value),
            ("contact_cost", self.contact_cost),
            ("offer_cost", self.offer_cost),
        ):
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0 (got {val}).")

    @property
    def unit_targeting_cost(self) -> float:
        return float(self.contact_cost + self.offer_cost)

    @property
    def breakeven_uplift(self) -> float:
        """Minimum predicted uplift required for a targeted customer to be model-estimated net positive."""
        if self.unit_targeting_cost == 0.0:
            return 0.0
        if self.conversion_value == 0.0:
            return float("inf")
        return float(self.unit_targeting_cost / self.conversion_value)


@dataclass(frozen=True)
class PolicySimulationResult:
    """Single-budget model-estimated policy simulation output."""

    outcome_basis: str
    budget_pct: float
    customers_targeted: int
    total_customers: int
    min_selected_predicted_uplift: float
    mean_selected_predicted_uplift: float
    n_negative_uplift_targeted: int
    model_est_incr_conversions: float
    random_est_incr_conversions: float
    model_est_lift_vs_random_conversions: float
    model_est_incr_revenue: float
    estimated_campaign_cost: float
    model_est_net_return: float
    random_est_net_return: float
    model_est_roi: float  # NaN when estimated_campaign_cost == 0


def simulate_single_budget(
    predicted_uplift: np.ndarray,
    budget_pct: float,
    economics: Optional[CampaignEconomics] = None,
    exclude_negative_uplift: bool = False,
) -> PolicySimulationResult:
    """Simulate a single targeting budget percentage using predicted uplift.

    Deterministic selection order: (-predicted_uplift, original_row_index).
    """
    uplift = np.asarray(predicted_uplift, dtype=np.float64).ravel()
    n = len(uplift)
    if n == 0:
        raise ValueError("predicted_uplift cannot be empty.")
    if not np.isfinite(uplift).all():
        raise ValueError("predicted_uplift contains NaN or Inf values.")
    if not np.isfinite(uplift).all():
        raise ValueError("predicted_uplift contains NaN or Inf values.")
    if not np.isfinite(budget_pct) or budget_pct < 0.0 or budget_pct > 100.0:
        raise ValueError(f"budget_pct must be in [0, 100] (got {budget_pct}).")

    econ = economics if economics is not None else CampaignEconomics()
    orig_idx = np.arange(n, dtype=np.int64)
    desc_order = np.lexsort((orig_idx, -uplift))
    sorted_u = uplift[desc_order]

    k_cap = int(round(n * (float(budget_pct) / 100.0)))
    k_cap = max(0, min(n, k_cap))
    selected = sorted_u[:k_cap]
    if exclude_negative_uplift and k_cap > 0:
        selected = selected[selected >= 0.0]

    k = int(len(selected))
    mean_all = float(np.mean(uplift))

    if k == 0:
        est_conv = 0.0
        rand_conv = 0.0
        min_u = float("nan")
        mean_u = float("nan")
        n_neg = 0
    else:
        est_conv = float(np.sum(selected))
        rand_conv = float(k * mean_all)
        min_u = float(selected[-1])
        mean_u = float(est_conv / k)
        n_neg = int(np.sum(selected < 0.0))

    est_rev = float(est_conv * econ.conversion_value)
    camp_cost = float(k * econ.unit_targeting_cost)
    est_net = float(est_rev - camp_cost)
    rand_net = float(rand_conv * econ.conversion_value - camp_cost)
    est_roi = float(est_net / camp_cost) if camp_cost > 0.0 else float("nan")

    return PolicySimulationResult(
        outcome_basis="MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED",
        budget_pct=float(budget_pct),
        customers_targeted=k,
        total_customers=n,
        min_selected_predicted_uplift=min_u,
        mean_selected_predicted_uplift=mean_u,
        n_negative_uplift_targeted=n_neg,
        model_est_incr_conversions=est_conv,
        random_est_incr_conversions=rand_conv,
        model_est_lift_vs_random_conversions=float(est_conv - rand_conv),
        model_est_incr_revenue=est_rev,
        estimated_campaign_cost=camp_cost,
        model_est_net_return=est_net,
        random_est_net_return=rand_net,
        model_est_roi=est_roi,
    )


def simulate_policy_curve(
    predicted_uplift: np.ndarray,
    budget_pcts: Iterable[float] = DEFAULT_BUDGET_PCTS,
    economics: Optional[CampaignEconomics] = None,
    exclude_negative_uplift: bool = False,
) -> pd.DataFrame:
    """Simulate targeting across multiple budget percentages and return a tidy DataFrame."""
    rows = [
        simulate_single_budget(
            predicted_uplift=predicted_uplift,
            budget_pct=b,
            economics=economics,
            exclude_negative_uplift=exclude_negative_uplift,
        ).__dict__
        for b in budget_pcts
    ]
    return pd.DataFrame(rows)


def find_profit_maximising_policy(
    predicted_uplift: np.ndarray,
    economics: Optional[CampaignEconomics] = None,
) -> PolicySimulationResult:
    """Identify the model-estimated net-return-maximising targeting threshold policy.

    Selects all customers with predicted_uplift > breakeven_uplift (0 customers if none qualify).
    """
    uplift = np.asarray(predicted_uplift, dtype=np.float64).ravel()
    n = len(uplift)
    if n == 0:
        raise ValueError("predicted_uplift cannot be empty.")
    if not np.isfinite(uplift).all():
        raise ValueError("predicted_uplift contains NaN or Inf values.")
    econ = economics if economics is not None else CampaignEconomics()
    thresh = econ.breakeven_uplift
    n_qualify = int(np.sum(uplift > thresh))
    opt_pct = 100.0 * (n_qualify / float(n))
    return simulate_single_budget(uplift, budget_pct=opt_pct, economics=econ, exclude_negative_uplift=False)
