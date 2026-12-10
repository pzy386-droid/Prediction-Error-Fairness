"""Selective Fairness Intervention (SFI): reliability of post-hoc fair allocation under prediction error.

Code for "When Fairness Interventions Backfire: A Reliability Theory for Post-Hoc Fair Allocation under Prediction
Error". See README.md for the map from paper results to experiments.
"""
from .data import PARTITIONS, TREATMENTS, load_data
from .fairness import FAIRNESS, gini
from .gates import conformal_threshold, sfic_radius, sfih_margin
from .pipeline import BETA, Pipeline, eval_assignment, giff_costs, run_trajectory, solve_window

__all__ = [
    "BETA",
    "FAIRNESS",
    "PARTITIONS",
    "TREATMENTS",
    "Pipeline",
    "conformal_threshold",
    "eval_assignment",
    "giff_costs",
    "gini",
    "load_data",
    "run_trajectory",
    "sfic_radius",
    "sfih_margin",
    "solve_window",
]
