"""Typed session state initialization and atomic dataset-change invalidation rules."""

from __future__ import annotations

from typing import Any, Dict, MutableMapping, Optional, Sequence

import streamlit as st

from src.app_core.config import DEFAULT_MODEL_ID, OperatingMode, resolve_model_id
from src.app_core.policy import CampaignEconomics
from src.app_core.validation import ValidatedDataset, ValidationReport

STATE_DEFAULTS: Dict[str, Any] = {
    "theme_mode": "dark",
    "active_dataset_key": None,
    "active_dataset_label": "No dataset loaded",
    "active_dataset_source": None,  # "registered_benchmark" | "uploaded_file" | None
    "active_operating_mode": OperatingMode.PRODUCTION_SCORING,
    "active_validation_report": None,
    "active_validated_dataset": None,
    "selected_model_ids": [DEFAULT_MODEL_ID],
    "primary_model_id": DEFAULT_MODEL_ID,
    "scored_batch": None,
    "scored_dataset_key": None,
    "economics": CampaignEconomics(conversion_value=50.0, contact_cost=0.50, offer_cost=0.0),
    "budget_pct": 20.0,
    "exclude_negative_uplift": False,
    "gt_eval_result": None,
    "gt_eval_signature": None,
    "obs_eval_result": None,
    "obs_eval_signature": None,
    "obs_eval_config": {"n_splits": 5, "propensity_clip": (0.02, 0.98), "random_state": 42},
    # Phase 5 onboarding, guided tour, and workflow confirmation state
    "tour_active": False,
    "tour_step": 0,
    "tour_completed": False,
    "tour_dismissed": False,
    "onboarding_completed": False,
    "last_action_notice": None,
}


def _resolve_store(state: Optional[MutableMapping[str, Any]]) -> MutableMapping[str, Any]:
    return st.session_state if state is None else state


def init_session_state(state: Optional[MutableMapping[str, Any]] = None) -> MutableMapping[str, Any]:
    """Initialize all canonical Uplift Lab session keys without overwriting existing values.

    Startup posture: starts with NO dataset loaded and Dark theme active by default.
    """
    store = _resolve_store(state)
    for key, default_val in STATE_DEFAULTS.items():
        if key not in store:
            if isinstance(default_val, list):
                store[key] = list(default_val)
            elif isinstance(default_val, dict):
                store[key] = dict(default_val)
            else:
                store[key] = default_val
    return store


def get_state(key: str, state: Optional[MutableMapping[str, Any]] = None) -> Any:
    """Read a canonical session state key, ensuring defaults are initialized."""
    store = init_session_state(state)
    if key not in STATE_DEFAULTS:
        raise KeyError(f"Unknown Uplift Lab session state key '{key}'.")
    return store[key]


def set_theme_mode(mode: str, state: Optional[MutableMapping[str, Any]] = None) -> str:
    """Switch active theme ('dark' or 'light') without invalidating loaded datasets or results."""
    normalized = mode.strip().lower()
    if normalized not in ("dark", "light"):
        raise ValueError(f"Unsupported theme mode '{mode}'. Expected 'dark' or 'light'.")
    store = init_session_state(state)
    store["theme_mode"] = normalized
    return normalized


def set_active_dataset(
    *,
    dataset_key: str,
    label: str,
    source: str,
    report: ValidationReport,
    validated: Optional[ValidatedDataset],
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Commit a new active dataset (or failed validation report) and atomically clear stale outputs.

    Always clears `scored_batch`, `gt_eval_result`, and `obs_eval_result` so outputs from
    a previous dataset can never leak onto a newly loaded dataset.
    """
    if source not in ("registered_benchmark", "uploaded_file"):
        raise ValueError(f"Invalid dataset source '{source}'.")
    store = init_session_state(state)
    store["active_dataset_key"] = dataset_key if validated is not None else None
    store["active_dataset_label"] = label if validated is not None else f"{label} (Validation Failed)"
    store["active_dataset_source"] = source
    store["active_operating_mode"] = report.mode
    store["active_validation_report"] = report
    store["active_validated_dataset"] = validated
    # Atomic downstream invalidation
    store["scored_batch"] = None
    store["scored_dataset_key"] = None
    store["gt_eval_result"] = None
    store["gt_eval_signature"] = None
    store["obs_eval_result"] = None
    store["obs_eval_signature"] = None
    store["last_action_notice"] = None
    if validated is not None:
        store["onboarding_completed"] = True


def clear_active_dataset(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Reset workspace to the clean no-dataset-loaded state while preserving user theme & economics."""
    store = init_session_state(state)
    store["active_dataset_key"] = None
    store["active_dataset_label"] = "No dataset loaded"
    store["active_dataset_source"] = None
    store["active_operating_mode"] = OperatingMode.PRODUCTION_SCORING
    store["active_validation_report"] = None
    store["active_validated_dataset"] = None
    store["scored_batch"] = None
    store["scored_dataset_key"] = None
    store["gt_eval_result"] = None
    store["gt_eval_signature"] = None
    store["obs_eval_result"] = None
    store["obs_eval_signature"] = None
    store["last_action_notice"] = None


def set_selected_models(
    model_ids: Sequence[str],
    primary_model_id: Optional[str] = None,
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Update selected/primary model IDs and clear cached scoring/eval if the model set changes."""
    store = init_session_state(state)
    resolved = list(dict.fromkeys(resolve_model_id(mid) for mid in model_ids))
    if not resolved:
        raise ValueError("At least one model_id must be selected.")

    primary = resolve_model_id(primary_model_id) if primary_model_id is not None else store["primary_model_id"]
    if primary not in resolved:
        primary = resolved[0]

    prev_set = set(store["selected_model_ids"])
    store["selected_model_ids"] = resolved
    store["primary_model_id"] = primary

    if set(resolved) != prev_set:
        store["scored_batch"] = None
        store["scored_dataset_key"] = None
        store["gt_eval_result"] = None
        store["gt_eval_signature"] = None
        store["obs_eval_result"] = None
        store["obs_eval_signature"] = None


# === Phase 5: Guided Tour & Action Confirmation State Helpers ===

TOUR_TOTAL_STEPS: int = 5


def start_tour(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Launch (or restart) the interactive 5-step guided tour from step 0."""
    store = init_session_state(state)
    store["tour_active"] = True
    store["tour_step"] = 0
    store["tour_dismissed"] = False


def next_tour_step(
    total_steps: int = TOUR_TOTAL_STEPS,
    state: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Advance the guided tour by one step, completing cleanly on the final step."""
    store = init_session_state(state)
    cur = int(store.get("tour_step", 0))
    if cur + 1 >= total_steps:
        finish_tour(state=store)
        return total_steps - 1
    store["tour_step"] = cur + 1
    store["tour_active"] = True
    return int(store["tour_step"])


def prev_tour_step(state: Optional[MutableMapping[str, Any]] = None) -> int:
    """Move back one step in the guided tour (clamped at 0)."""
    store = init_session_state(state)
    cur = int(store.get("tour_step", 0))
    store["tour_step"] = max(0, cur - 1)
    store["tour_active"] = True
    return int(store["tour_step"])


def skip_tour(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Dismiss the guided tour without blocking later restarts."""
    store = init_session_state(state)
    store["tour_active"] = False
    store["tour_dismissed"] = True


def finish_tour(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Mark the guided tour and initial onboarding as completed."""
    store = init_session_state(state)
    store["tour_active"] = False
    store["tour_completed"] = True
    store["tour_dismissed"] = False
    store["onboarding_completed"] = True


def set_action_notice(
    *,
    title: str,
    body: str,
    tone: str = "positive",
    next_page: Optional[str] = None,
    next_label: Optional[str] = None,
    state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Record a verified post-action confirmation & next-step prompt in session state."""
    store = init_session_state(state)
    store["last_action_notice"] = {
        "title": title,
        "body": body,
        "tone": tone,
        "next_page": next_page,
        "next_label": next_label,
        "dataset_key": store.get("active_dataset_key"),
    }


def clear_action_notice(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Clear the active post-action confirmation banner."""
    store = init_session_state(state)
    store["last_action_notice"] = None
