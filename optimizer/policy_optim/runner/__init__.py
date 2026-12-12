"""Iteration runner — orchestrates gateway + judges + optimizers + recorder.

Currently exposes evaluation utilities only (used by
scripts/run_mini_matrix.py).
"""
from .eval import (
    PerExampleResult,
    StratifiedMetrics,
    compute_metrics,
    make_minibatch_examples,
    make_score_fn,
    run_judge_on_examples,
)

__all__ = [
    "PerExampleResult",
    "StratifiedMetrics",
    "compute_metrics",
    "make_minibatch_examples",
    "make_score_fn",
    "run_judge_on_examples",
]
