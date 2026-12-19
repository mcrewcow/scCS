"""Reproducible examples for scCS. Fitted inputs are independent of simulation."""

from .demo import simulate_conditions
from .inputs import pancreas, prepare_inputs, schwann
from .summaries import (
    compare_velocity_models,
    condition_summary,
    label_association_extremes,
    ordering_thirds,
    resolve_present_genes,
    row_js,
    sensitivity_summary,
    terminal_summary,
    test_summary,
)

__all__ = [
    "pancreas",
    "schwann",
    "prepare_inputs",
    "simulate_conditions",
    "compare_velocity_models",
    "condition_summary",
    "label_association_extremes",
    "ordering_thirds",
    "resolve_present_genes",
    "row_js",
    "sensitivity_summary",
    "terminal_summary",
    "test_summary",
]
