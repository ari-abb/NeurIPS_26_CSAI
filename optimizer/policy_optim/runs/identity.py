"""Run identity — uniquely names a (judge × optimizer × LLM × seed × random_seed) cell.

Why this matters: the matrix bake-off runs 93 cells, each producing its own
artifacts (events.jsonl, iterations.parquet, manifest.yaml, memory.jsonl,
policy files). If two cells collide on a path, one silently overwrites the
other's logs and (for APO) inherits the other's memory. This module ensures
that never happens.

Anatomy of a cell identifier — six values plus a UUID:

    <judge_id>__<optimizer_id>__<optimizer_llm>__seed<X>__rs<N>__<uuid8>

Example:
    gpt_oss_safeguard__apo__gpt_oss_20b__seedA__rs42__a3f1c2d0

The UUID8 suffix is per-invocation, so re-running the exact same logical
cell always produces a fresh directory. To resume after a crash, pass the
old UUID explicitly via `RunIdentity(...)`; the default `RunIdentity.new(...)`
factory always mints a fresh one.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


# Canonical optimizer ids (mirror what config files use)
OptimizerId = Literal["opro", "apo", "textgrad", "mipro_v2", "gepa", "baseline"]
OptimizerLlmId = Literal["gpt_oss_20b", "gpt_oss_120b", "none"]
SeedLabel = Literal["A", "B"]


@dataclass(frozen=True)
class RunIdentity:
    """Immutable cell identity. Use `RunIdentity.new(...)` to mint a fresh
    one with a random UUID suffix; construct directly only when resuming.
    """

    experiment_id: str
    judge_id: str
    optimizer_id: str
    optimizer_llm: str
    seed_label: str
    random_seed: int
    run_uuid: str

    @classmethod
    def new(
        cls,
        experiment_id: str,
        judge_id: str,
        optimizer_id: str,
        optimizer_llm: str,
        seed_label: str,
        random_seed: int,
    ) -> RunIdentity:
        """Mint a fresh identity with a random 8-char hex UUID suffix.

        Use this for every new cell invocation. The UUID guarantees that
        even if all six logical-identity fields match an earlier run, the
        directory path is fresh and no collision is possible.
        """
        return cls(
            experiment_id=experiment_id,
            judge_id=judge_id,
            optimizer_id=optimizer_id,
            optimizer_llm=optimizer_llm,
            seed_label=seed_label,
            random_seed=random_seed,
            run_uuid=uuid.uuid4().hex[:8],
        )

    def dir_name(self) -> str:
        """Short directory name encoding the full cell identity."""
        return (
            f"{self.judge_id}__{self.optimizer_id}__{self.optimizer_llm}__"
            f"seed{self.seed_label}__rs{self.random_seed}__{self.run_uuid}"
        )

    def run_dir(self, data_base: Path) -> Path:
        """Compute the per-cell run directory under `<data_base>/<experiment_id>/runs/`.

        Does NOT create the directory. Use `create_run_dir(...)` from
        `policy_optim.runs.run_dir` for that — it includes the collision guard.
        """
        return data_base / self.experiment_id / "runs" / self.dir_name()

    def to_dict(self) -> dict:
        """Serializable form for embedding in manifests / events.jsonl rows."""
        return {
            "experiment_id": self.experiment_id,
            "judge_id": self.judge_id,
            "optimizer_id": self.optimizer_id,
            "optimizer_llm": self.optimizer_llm,
            "seed_label": self.seed_label,
            "random_seed": self.random_seed,
            "run_uuid": self.run_uuid,
        }
