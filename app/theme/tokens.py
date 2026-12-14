"""Linear + Vercel inspired semantic design tokens for Dark (default) and Light themes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

ThemeMode = Literal["dark", "light"]


@dataclass(frozen=True)
class ThemeTokens:
    """Single semantic token contract shared by Dark and Light themes."""

    mode: ThemeMode
    bg_canvas: str
    bg_sidebar: str
    bg_surface: str
    bg_surface_elevated: str
    border_subtle: str
    border_strong: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_subtle: str
    focus_ring: str
    positive_fg: str
    positive_bg: str
    warning_fg: str
    warning_bg: str
    danger_fg: str
    danger_bg: str
    info_fg: str
    info_bg: str
    benchmark_fg: str
    benchmark_bg: str
    chart_grid: str
    chart_zero_line: str
    oracle_color: str
    random_color: str
    font_sans: str = "'Inter', 'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    font_mono: str = "'JetBrains Mono', 'Geist Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace"


DARK_THEME = ThemeTokens(
    mode="dark",
    bg_canvas="#0B0C0E",
    bg_sidebar="#0E1013",
    bg_surface="#121417",
    bg_surface_elevated="#181B20",
    border_subtle="#22262D",
    border_strong="#323842",
    text_primary="#EDEDEF",
    text_secondary="#9BA1A6",
    text_muted="#7E8691",  # >= 4.9:1 on #0B0C0E and >= 4.6:1 on #121417 (WCAG AA)
    accent="#5E6AD2",
    accent_hover="#6E7AE2",
    accent_subtle="rgba(94, 106, 210, 0.14)",
    focus_ring="#818CF8",
    positive_fg="#22C55E",
    positive_bg="rgba(34, 197, 94, 0.12)",
    warning_fg="#F59E0B",
    warning_bg="rgba(245, 158, 11, 0.12)",
    danger_fg="#EF4444",
    danger_bg="rgba(239, 68, 68, 0.12)",
    info_fg="#38BDF8",
    info_bg="rgba(56, 189, 248, 0.12)",
    benchmark_fg="#A78BFA",
    benchmark_bg="rgba(167, 139, 250, 0.14)",
    chart_grid="#22262D",
    chart_zero_line="#3A414C",
    oracle_color="#A78BFA",
    random_color="#8B949E",
)

LIGHT_THEME = ThemeTokens(
    mode="light",
    bg_canvas="#FAFAFA",
    bg_sidebar="#F4F4F5",
    bg_surface="#FFFFFF",
    bg_surface_elevated="#F4F4F6",
    border_subtle="#E4E4E7",
    border_strong="#D4D4D8",
    text_primary="#09090B",
    text_secondary="#52525B",
    text_muted="#63636B",  # >= 5.6:1 on #FAFAFA and >= 5.9:1 on #FFFFFF (WCAG AA)
    accent="#4F46E5",
    accent_hover="#4338CA",
    accent_subtle="rgba(79, 70, 229, 0.08)",
    focus_ring="#4F46E5",
    positive_fg="#15803D",
    positive_bg="#F0FDF4",
    warning_fg="#B45309",
    warning_bg="#FFFBEB",
    danger_fg="#B91C1C",
    danger_bg="#FEF2F2",
    info_fg="#0369A1",
    info_bg="#F0F9FF",
    benchmark_fg="#6D28D9",
    benchmark_bg="#F5F3FF",
    chart_grid="#E4E4E7",
    chart_zero_line="#A1A1AA",
    oracle_color="#7C3AED",
    random_color="#71717A",
)

# Colorblind-safe permanent model identities across every page & chart
MODEL_COLORS_DARK: Dict[str, str] = {
    "x_learner": "#6366F1",
    "s_learner": "#2DD4BF",
    "propensity_or_logit_boost": "#F59E0B",
    "dr_learner": "#38BDF8",
    "t_learner": "#FB7185",
}

MODEL_COLORS_LIGHT: Dict[str, str] = {
    "x_learner": "#4F46E5",
    "s_learner": "#0D9488",
    "propensity_or_logit_boost": "#D97706",
    "dr_learner": "#0284C7",
    "t_learner": "#E11D48",
}

_DISPLAY_TO_ID: Dict[str, str] = {
    "x-learner": "x_learner",
    "s-learner": "s_learner",
    "propensity-or-logitboost": "propensity_or_logit_boost",
    "dr-learner": "dr_learner",
    "t-learner": "t_learner",
}


def get_theme_tokens(mode: str = "dark") -> ThemeTokens:
    """Return the frozen ThemeTokens for 'dark' (default) or 'light'."""
    key = mode.strip().lower()
    if key == "dark":
        return DARK_THEME
    if key == "light":
        return LIGHT_THEME
    raise ValueError(f"Unsupported theme mode '{mode}'. Expected 'dark' or 'light'.")


def get_model_color(model_identifier: str, mode: str = "dark") -> str:
    """Return the permanent categorical hex color for a CP10 model ID or display name."""
    tokens = get_theme_tokens(mode)
    palette = MODEL_COLORS_DARK if tokens.mode == "dark" else MODEL_COLORS_LIGHT
    key = model_identifier.strip().lower()
    canonical = _DISPLAY_TO_ID.get(key, key)
    if canonical in palette:
        return palette[canonical]
    if "oracle" in key:
        return tokens.oracle_color
    if "random" in key:
        return tokens.random_color
    return tokens.accent


def _hex_to_rgb(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color, got '{hex_color}'.")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a 6-digit hex color."""
    r, g, b = _hex_to_rgb(hex_color)
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two 6-digit hex colors (range [1.0, 21.0])."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)
