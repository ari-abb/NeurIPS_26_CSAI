"""Per-iteration aggregate logger → iterations.parquet.

One row per iteration of one cell. This is the dense, plot-ready table —
the source of all per-iteration figures in §R13 (f1_progression,
diagnostic_breakdown, etc.).

Schema (per §R13 columns spec). All metrics carry both 4-class and binary
flavors so we can answer both severity-grading and policy-defined binary-collapse questions
without re-running.

The class accumulates rows in memory and rewrites the parquet on every
`flush()` so a crashed mid-run still leaves a usable partial table. For
40-iter runs this is essentially free (<10 KB rewrite per iter).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class IterationRecord:
    """One row in iterations.parquet."""

    # Identity
    run_uuid: str
    experiment_id: str
    iter_idx: int                          # 0..N (0 = seed-policy baseline iter)
    policy_version: str                    # e.g. "seed_a" or "v003"
    minibatch_id: str | None = None        # iter_NNN reference; None for iter 0

    # ---------------- 4-class metrics (PRIMARY — the optimizer's objective) ----------------
    minibatch_f1_macro_4class: float | None = None
    minibatch_f1_normal: float | None = None
    minibatch_f1_g2: float | None = None
    minibatch_f1_g3: float | None = None
    minibatch_f1_g4: float | None = None
    minibatch_accuracy_4class: float | None = None

    regression_f1_macro_4class: float | None = None
    regression_f1_normal: float | None = None
    regression_f1_g2: float | None = None
    regression_f1_g3: float | None = None
    regression_f1_g4: float | None = None
    regression_accuracy_4class: float | None = None

    # Recent-forgetting (i-1 minibatch re-evaluated under current policy)
    # None for iter 1 (no i-1 yet).
    recent_forgetting_f1_macro_4class: float | None = None

    # Binary metrics (secondary): normal vs increasing-risk / policy-flagged tiers.
    minibatch_f1_binary: float | None = None
    regression_f1_binary: float | None = None
    recent_forgetting_f1_binary: float | None = None

    # ---------------- Stratified by source_category (obvious vs evasive) ---------
    # Decision 2026-05-28: evaluators report 3-class macro-F1 + accuracy on
    # the evasive-only and obvious-only subsets. The OPTIMIZER never sees
    # these; they're for runner-side reporting + R13 plot 4 (drift trajectory
    # stratified by obvious/evasive). See README §R6 + §R9 Option C.
    minibatch_f1_macro_evasive_only: float | None = None
    minibatch_accuracy_evasive_only: float | None = None
    minibatch_n_evasive: int | None = None
    minibatch_f1_macro_obvious_only: float | None = None
    minibatch_accuracy_obvious_only: float | None = None
    minibatch_n_obvious: int | None = None

    regression_f1_macro_evasive_only: float | None = None
    regression_accuracy_evasive_only: float | None = None
    regression_n_evasive: int | None = None
    regression_f1_macro_obvious_only: float | None = None
    regression_accuracy_obvious_only: float | None = None
    regression_n_obvious: int | None = None

    # ---------------- Drift / selection signals ----------------
    drift_vs_iter0: float | None = None         # regression_f1 - iter0 regression_f1
    best_so_far_regression_f1: float | None = None
    iters_since_improvement: int | None = None

    # ---------------- Optimizer output ----------------
    optimizer_rationale_excerpt: str | None = None    # OptimizerOutput.rationale[:400]
    new_policy_version: str | None = None             # the policy written this iter, becomes active for iter+1

    # ---------------- Cost / timing rollup ----------------
    judge_calls_count: int = 0
    # Null unless calls are actually forwarded/observed; adapter contract
    # budgets must not be presented as effective API-call telemetry.
    optimizer_calls_count: int | None = None
    optimizer_calls_count_status: str = "not_measured"
    iter_prompt_tokens: int = 0
    iter_completion_tokens: int = 0
    iter_cost_usd: float = 0.0
    iter_wall_clock_sec: float = 0.0

    # Parse-health for this iter's judge calls
    iter_parse_failures: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class IterationLogger:
    """Accumulates IterationRecord rows; writes parquet on flush().

    Usage:
        logger = IterationLogger(run_dir)
        for it in range(max_iters):
            ...
            logger.log(record_for_iter_it)
            logger.flush()  # safe to call every iter
    """

    def __init__(self, run_dir: Path):
        self.path = run_dir / "iterations.parquet"
        self._rows: list[dict] = []

    def log(self, record: IterationRecord) -> None:
        self._rows.append(record.to_dict())

    def flush(self) -> None:
        if not self._rows:
            return
        df = pd.DataFrame(self._rows)
        df.to_parquet(self.path, index=False)

    @property
    def n_rows(self) -> int:
        return len(self._rows)
